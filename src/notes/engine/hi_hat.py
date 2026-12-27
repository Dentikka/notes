"""Paired cymbals with fixed resonant bands and pressure-dependent losses."""
from __future__ import annotations

from bisect import bisect_left

import numpy as np
from scipy.signal import oaconvolve

from notes.engine.drum_physics import impact
from notes.ir.gm import GM_DRUM_NAMES


def unit(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not 0 <= value <= 1):
        raise ValueError(f'{name} must be in [0, 1]')
    return float(value)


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


def _response(sr, tune, gap, color, vel):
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


def plate_hat(sr, rng, vel, tune, decay, gap, color, *, pedal=False):
    """Filtered stochastic modes driven by a fresh broadband contact."""
    if pedal:
        gap, tune, decay = 0., 1., 1.
    n = max(1, round(sr*(.38 if pedal else (.46+1.6*gap)*decay)))
    t = np.arange(n)/sr
    u = t/decay
    filters = _response(sr, tune, gap, color, vel)
    strike = impact(n, sr, rng, hardness=.55 if pedal else .78+.2*vel, length=.00075 if pedal else .0005)
    excitation = rng.standard_normal(n+filters.shape[1]-1)
    bass, metal = oaconvolve(excitation[None], filters, mode='valid', axes=-1)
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
