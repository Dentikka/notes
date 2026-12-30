"""Paired cymbals with fixed resonant bands and pressure-dependent losses."""
from __future__ import annotations

from bisect import bisect_left

import numpy as np
from scipy.signal import firwin, oaconvolve

from notes.engine.drum_physics import impact
from notes.ir.gm import GM_DRUM_NAMES


def unit(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not 0 <= value <= 1):
        raise ValueError(f'{name} must be in [0, 1]')
    return float(value)


def stick_gain(velocity, gap, amount):
    """Relative gain on top of vel_gain, from MuldjordKit stick dynamics.

    Interpolating dB on log velocity keeps the combined response monotone.
    Below the softest layer hold the correction, so silence stays silent.
    """
    if not amount or velocity <= 0. or velocity >= 1.:
        return 1.
    knots = np.log((.03, .10, .21, .35, .50, .70, .90, 1.))
    v = np.log(velocity)
    closed = np.interp(v, knots, (17., 9.5, 5., 1.6, .3, .2, .15, 0.))
    opened = np.interp(v, knots, (23., 17., 13., 9.5, 6., 2.7, .55, 0.))
    return 10.**(amount*(closed+gap*(opened-closed))/20.)


def opening(pitch, params):
    """Effective gap at a hit. Unrelated sounds do not move the pedal."""
    name = params.get('sound') or GM_DRUM_NAMES.get(int(round(pitch)))
    if 'hat_openness' in params:
        if name not in ('hat', 'open_hat'):
            raise ValueError('hat_openness requires a stick hit on the hi-hat')
        return unit(params['hat_openness'], 'hat_openness')
    return {'hat': 0., 'pedal_hat': 0., 'open_hat': 1.}.get(name)


def pedal_motion(events, tempo, ctx):
    """Pedal positions on a single kit in absolute samples. Closure wins ties."""
    positions = {}
    for e in events:
        gap = opening(e.pitch, dict(e.params))
        if gap is not None:
            at = ctx.samples(tempo.seconds(e.time))
            positions[at] = min(gap, positions.get(at, 1.))
    return sorted(positions.items())


def damp_plate(wave, sr, start, gap, positions):
    """Pressure damps previous strikes causally without reviving dead modes."""
    if not gap:
        return wave
    index = bisect_left(positions, (start, 0.))
    out = wave
    for i in range(index, len(positions)):
        at, target = positions[i]
        offset = at-start
        if offset >= len(wave) or gap == 0:
            break
        if target >= gap:
            continue
        if out is wave:
            out = wave.copy()
        time = np.arange(len(wave)-offset)/sr
        # Added loss grows as the plates approach. Repeated open strikes
        # do not interrupt each other. A full closure adds 36 / s.
        rate = 36.*((1.-target)**2-(1.-gap)**2)
        out[offset:] *= np.exp(-rate*time)
        gap = target
    return out


# Two designed spectra of cymbal pairs. Levels are broad noise densities
# in dB. The same resonances recur under different stick impulses.
_HZ = (40., 110., 220., 360., 520., 800., 1350., 2000., 3000., 4500., 6200.,
       7800., 9500., 11000., 13000., 15500., 18000., 21000.)
_DARK = np.array([
    [-35, -14, 1, -3, -13, -11, -11, -12, -10, -5, -4, -5, -5, -9, -12, -14, -20, -32],
    [-35, -13, -11, -7, -3, -11, -4, -10, -9, -4, -6, -8, -8, -12, -18, -22, -28, -36],
])
_BRIGHT = np.array([
    [-45, -27, -13, -11, -10, -9, -14, -16, -16, -8, -4, -1, 0, -2, -6, -14, -23, -32],
    [-45, -26, -18, -6, -4, -6, -11, -15, -16, -11, -6, -1, 0, -1, -7, -15, -26, -36],
])


_LOOSE = np.array([
    [-34, -16, -5, -10, -11, -11, -12, -12, -11, -7, -7, -5, -4, -4, -1, 0, -6, -16],
    [-34, -17, -16, -7, -1, -14, -10, -13, -7, -6, -8, -6, -5, -4, -1, -5, -11, -20],
])


def _response(sr, tune, gap, color, vel, *, loose=False):
    # Designing both filters from the same real spectrum allows their
    # responses to add coherently. These FIRs contain no recorded audio.
    size = 2**round(np.log2(max(256., .048*sr)))
    f = np.fft.rfftfreq(size, 1./sr)
    virtual = f/tune
    db = (1.-color)*_DARK+color*_BRIGHT
    curve = (1.-gap)*db[0]+gap*db[1]
    density = np.interp(virtual, _HZ, curve)
    # Soft closed hits expose the lower contact thud. This tilt fades
    # as the plates separate and the metal wash dominates.
    density += (vel-.65)*(1.-1.25*gap)*np.clip(3.*np.log2(np.maximum(virtual, 100.)/3500.), -14., 6.)
    if loose:
        density = np.interp(virtual, _HZ, (1.-gap)*_LOOSE[0]+gap*_LOOSE[1])
        density += color*np.clip(1.5*np.log2(np.maximum(virtual, 100.)/5000.), -5., 3.)
        density += (vel-.6)*2.*(virtual > 9000.)
    # Locally coloured modes, avoiding harmonically related line spectra.
    for center, peak in ((515., gap*6.), (1360., (1.-color)*gap*9.), (2820., (1.-color)*gap*6.),
                         (3770., 5.), (4710., 6.), (4970., 7.), (5520., 5.), (6220., 7.),
                         (7380., 3.+4.*color), (8180., 4.), (9180., 5.), (9960., 4.+2.*color), (10500., 6.)):
        density += peak/(1.+((virtual-center)/(28.+.004*center))**2)
    amplitude = 10.**(density/20.)
    amplitude *= np.minimum(1., (virtual/100.)**2)
    amplitude *= np.clip((.49-f/sr)/.05, 0., 1.)
    low = 1./(1.+(virtual/1800.)**4)
    filters = np.fft.irfft(np.stack((amplitude*low, amplitude*(1.-low))))
    filters = np.roll(filters, size//2, axis=1)*np.hanning(size)
    return filters/max(1e-12, np.linalg.norm(filters.sum(axis=0)))


def _diffuse(n, sr, rng, tune, gap):
    """Unresolved modes between the sparse low resonances of the plates."""
    size = 2**round(np.log2(max(256., .048*sr)))
    hz = np.fft.rfftfreq(size, 1./sr)/tune
    hi = np.interp(gap, [.5, .75, .875, 1.], [14800., 14300., 11600., 6100.])
    lo = min(1100., .18*sr/tune)
    shape = (hz**2/(hz**2+lo**2))/(1.+(hz/hi)**6)
    for center, level in ((1800., 1.), (2510., 1.4), (3490., 1.6), (3870., 2.2),
                          (4240., 1.8), (4820., 1.5), (10120., 1.)):
        shape *= 1.+level/(1.+((hz-center)/53.)**2)
    shape *= np.clip((.49-hz*tune/sr)/.05, 0., 1.)
    kernel = np.roll(np.fft.irfft(shape), size//2)*np.hanning(size)
    kernel /= max(1e-12, np.linalg.norm(kernel))
    return oaconvolve(rng.standard_normal(n+size-1), kernel, mode='valid')


def _ring(t, sr, rng, tune, decay, gap, vel, diffusion):
    """Two low plate modes and a cloud of weaker, faster flexural modes."""
    out = np.zeros_like(t)
    if gap <= .5:
        return out
    tau = np.interp(gap, [.5, .625, .75, .875, 1.], [.25, .48, 1.06, 1.45, 1.78])
    strength = np.interp(gap, [.5, .625, .75, .875, 1.], [0., .13, .31, .32, .30])
    # Each hit excites the same families of modes with slightly different
    # weights and phases. Material losses increase toward the treble.
    centers = np.array([454., 494., 624., 1030., 1378., 1790., 1910., 2520., 2960., 3510., 3850., 4190., 4850.])
    low = np.clip((gap-.62)/.38, 0., 1.)
    amplitudes = np.array([.22+.85*low, .27+.7*low, .31, .23, .36, .34, .18, .4, .26, .33, .45, .26, .28])
    amplitudes *= rng.uniform(.72, 1.28, len(centers))
    amplitudes /= np.linalg.norm(amplitudes)
    for hz, amplitude in zip(centers, amplitudes, strict=True):
        pair = hz*tune*(1.+rng.uniform(-.002, .002))
        if pair+3. >= .45*sr:
            continue
        alpha = (1.+.7*(hz/3800.)**1.5)/(tau*decay)
        phase = rng.uniform(0., 2*np.pi, 2)
        partner = pair+rng.uniform(1., 3.)
        mode = np.sin(2*np.pi*pair*t+phase[0])+.45*np.sin(2*np.pi*partner*t+phase[1])
        out += amplitude*mode*np.exp(-alpha*t)
    if diffusion:
        # A part-open pair sustains a wide rattle. At full separation the
        # faster high losses expose more of the low beating modes.
        amount = diffusion*np.interp(gap, [.5, .75, .875, 1.], [.82, .78, .65, .38])
        noise = _diffuse(len(t), sr, rng, tune, gap)
        noise *= .78*np.exp(-1.12*t/(tau*decay))
        out = np.sqrt(1.-amount)*out+np.sqrt(amount)*noise
    return out*(1.-np.exp(-t/.027))*strength*(1.15+.4*vel)


def _plate_contact(bass, metal, u, gap, strength, loose, sr, color, response):
    """Short flexural response and faster loss of high modes as the plates meet."""
    weight = strength*np.interp(gap, (0., .5, .625), (1., .7, 0.))
    if not weight:
        return
    # Keep the first stick impulse. The low plate moves most just after
    # the impact, with a second, weaker response as the two plates settle.
    curve = np.interp(u, (0., .0015, .004, .008, .012, .024, .065, .115, .2, .34),
                      (0., 0., 5., 5., 0., 0., 1.5, 2., 0., 0.))
    if loose:
        curve *= .45
        curve += np.interp(u, (.03, .12, .25, .48), (0., 3., 6., 6.)) * max(0., 1.-3.*gap)
    bass *= 10.**(weight*curve/20.)
    if sr > 18000:
        # A symmetric FIR keeps the two paths in phase during the fade.
        depth = .4 if loose else .63-.34*color
        blend = weight*depth*np.interp(u, (.045, .12, .24), (0., 1., 1.))
        kernel = firwin(2*round(.0003*sr)+1, 6800., fs=sr)
        low = oaconvolve(metal, kernel, mode='same')
        metal += blend*(low-metal)
        # Normalize the expected power of the filtered excitation. Use
        # the known filter response, never the future tail of the hit.
        delta = np.convolve(response, kernel, mode='same')-response
        power = response @ response
        if power > 1.e-14:
            change = blend*(2.*(response @ delta) + blend*(delta @ delta))
            metal *= np.sqrt(power/np.maximum(power+change, 1.e-14))


def plate_hat(sr, rng, vel, tune, decay, gap, color, *, pedal=False, loose=False, diffusion=0., contact=0.):
    """Filtered stochastic modes driven by a fresh broadband contact."""
    if pedal:
        gap, tune, decay = 0., 1., 1.
    duration = .46+1.6*gap
    if loose:
        duration += 6.*np.clip((gap-.5)*2., 0., 1.)
    n = max(1, round(sr*(.38 if pedal else duration*decay)))
    t = np.arange(n)/sr
    u = t/decay
    filters = _response(sr, tune, gap, color, vel, loose=loose)
    # Keep the distribution of mode weights and phases independent of
    # the number of noise frames requested by the pedal position.
    modes = np.random.default_rng(rng.integers(2**63, dtype=np.uint64)) if loose else None
    strike = impact(n, sr, rng, hardness=.55 if pedal else .78+.2*vel, length=.00075 if pedal else .0005)
    excitation = rng.standard_normal(n+filters.shape[1]-1)
    bass, metal = oaconvolve(excitation[None], filters, mode='valid', axes=-1)
    if contact and not pedal:
        _plate_contact(bass, metal, u, gap, contact, loose, sr, color, filters[1])
    if loose:
        if pedal:
            closing = np.minimum(t/.027, 1.)**2*np.exp(-np.maximum(0., t-.027)/.027)
            return (bass+metal+.3*np.sin(2*np.pi*220*t))*closing
        # Partially separated plates can rattle longer than the initial
        # contact on a free plate. The slow ring follows a separate clock.
        tau = np.interp(gap, [0., .125, .25, .375, .5, .625, .75, .875, 1.],
                        [.034, .066, .088, .14, .22, .29, .26, .215, .175])
        tau *= .72+.56*vel
        rise = 1.-np.exp(-t/(.0005+.0015*gap))
        burst = (bass+metal)*rise*np.exp(-u/tau)
        return burst+.8*strike+_ring(t, sr, modes, tune, decay, gap, vel, diffusion)
    tau = (.033+.011*vel)+(.14+.15*vel)*gap**1.65
    if pedal:
        tau = .031
    # Additional losses after the initial ring. The foot impulse has no
    # sustained stick shimmer. A weak, slower low tail remains when closed.
    late = np.maximum(0., u-.28*gap)
    contact = 1.-np.exp(-u/(.0007+.004*gap))
    metal *= contact*np.exp(-u/tau-(late/(.21+.18*gap))**2*(1.-.6*color))
    bass *= (.92*np.exp(-u/(tau*(1.-.25*gap)))+.08*np.exp(-u/(.10+.18*gap)))
    stick = (.95-.5*gap)*strike
    if pedal:
        stick += .6*np.sin(2*np.pi*510*t)*np.exp(-u/.014)
    return bass+metal+stick
