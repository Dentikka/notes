"""Procedural bronze cymbals with separate impact, diffuse and ringing fields."""
from __future__ import annotations

from bisect import bisect_right

import numpy as np
from scipy.fft import irfft, next_fast_len

from notes.engine.dsp import fade, stable_seed
from notes.engine.hi_hat import unit
from notes.ir.gm import GM_DRUM_NAMES

NAMES = ('ride', 'ride_bell', 'crash', 'china')
RING_SECONDS = 8.
_EDGES = (135, 220, 430, 800, 1400, 2400, 4000, 6800, 11000, 16500, 20500)
# Broad relative shifts in dB. The bright end approximates the balance
# of a processed 16-inch crash played with the tip or shoulder of the stick.
_FOCUS = np.array([-22., -18., -22., -19., -17., -8., 0., 4.5, 6.5, 0.])
# Stick lifetime, diffuse rise and resonance rise, seconds.
_STAGES = {'ride': (.022, .006, .06), 'ride_bell': (.024, .004, .032),
           'crash': (.034, .065, .11), 'china': (.028, .023, .06)}
# MuldjordKit-based scalar fits (tools/cymbal_fit.py). Per octave-like
# band: soft and loud gains in dB for each field, extra body loss and
# sustained loss in dB/s. No sampled waves, phases or impulse responses.
_TABLE = {
    'ride': (
        (-29.3, -31.9, -28.7, -26.9, -34.3, -32.9, 21.8, 2.4),
        (-15.6, -12.8, -22.2, -13.3, -9.3, -27.2, 15.9, 4.8),
        (-16.6, -13.9, -18.1, -16.8, -14.6, -22.6, 12.3, 2.9),
        (-11.1, -15.1, -19.1, -13.8, -17.2, -22.1, 45.4, 4.1),
        (-70.2, -19.9, -19, -70.2, -16, -16.1, 33.1, 5.2),
        (-16.8, -8.7, -14.8, -15.9, -9, -13.1, 22.6, 7.6),
        (-4.6, -3.7, -10.4, -4.9, -4.5, -10.3, 45.5, 10.3),
        (-0.3, -5.3, -14.7, -1.7, -5.2, -15.6, 26.1, 16.3),
        (-3.2, -14.1, -36.8, -3.2, -10.3, -35.6, 46.6, 28.3),
        (-16, -50.7, -74, -11.9, -46.3, -74, 23.9, 35.2),
    ),
    'ride_bell': (
        (-36.9, -44.6, -47.1, -44.1, -47.2, -54.4, 37.2, 1.5),
        (-26.5, -37.1, -34.7, -33.5, -25.6, -42.4, 27.5, 3.2),
        (-21.1, -31.7, -38.6, -29.6, -23.9, -34.3, 26.4, 3.3),
        (-35.2, -22.6, -31.6, -35.2, -25.1, -35.9, 21.7, 3.9),
        (-10.1, -12.5, -10.1, -12.1, -13.8, -10.8, 31.9, 10),
        (-5, -4.6, -21.9, -2, -7.3, -19.7, 84.1, 11.6),
        (-0.2, -12.9, -17.2, 1.9, -3.8, -17.7, 45.9, 15.5),
        (2.9, -11.7, -27.3, 0.9, -10.6, -27.9, 36.4, 20.9),
        (-8.5, -28.4, -47.5, -10.6, -28.8, -47.7, 44.3, 26.6),
        (-28.2, -74, -61, -26.8, -74, -61, 25, 35.3),
    ),
    'crash': (
        (-23.3, -21.9, -33.4, -28.8, -21.2, -47.9, 54.5, 5.5),
        (-0.3, -9, -33.7, -5.3, -22.4, -48.5, 18.8, 4.1),
        (-0.7, -1.2, -17.9, -1.8, -11.6, -30.9, 28.2, 9.4),
        (-10.3, -7.4, -16.9, -2.6, -13.9, -31.1, 32.6, 8.3),
        (-21.2, -2.4, -10.2, -17.9, -3.6, -22.2, 48.6, 8.6),
        (-13.5, -2.1, -4, -26.3, -0.9, -14.1, 24.3, 10.5),
        (-10.3, 0.7, -6.1, -20.4, 2.7, -14, 20.5, 12.9),
        (-9.3, -6.6, -16.3, -17.8, -2.7, -17.6, 11.2, 16.7),
        (-13.4, -17.7, -72.9, -25.2, -13.2, -72.9, 8.6, 22.8),
        (-19.1, -26.7, -34.4, -25.5, -26.4, -24.8, 41.2, 41.4),
    ),
    'china': (
        (-33.5, -27.8, -42.3, -34.4, -29.8, -42.6, 34.9, 11.9),
        (-17.7, -24, -33.2, -25.7, -26.7, -41.7, 60, 3.9),
        (-12.1, -17.7, -26.2, -17.4, -26.6, -38.5, 23.3, 5.7),
        (-7.3, -6.8, -16.5, -7.7, -15.3, -27.9, 16, 9.4),
        (-3.2, -0.8, -8.5, -4.1, -3.8, -20.9, 30.3, 12.8),
        (-10.3, -4.9, -7.4, -7.7, -4.7, -19.9, 20.4, 21.2),
        (-11.2, -6.5, -8.2, -9.2, -1.8, -12, 15.1, 33.9),
        (-14.1, -9.8, -74, -11.8, -1.6, -74, 33.3, 18.1),
        (-20, -21.9, -74, -20.4, -9.3, -74, 34.6, 26.2),
        (-27.4, -34.6, -74, -24.1, -18.7, -74, 33.8, 36.6),
    ),
}

# Dominant families among many unresolved modes. Bell and bow excite
# the same metal at different strengths. No fixed low-frequency hum.
_CENTRES = {
    'ride': (172, 226, 284, 355, 403, 466, 542, 595, 678, 754, 778, 837, 912, 1211, 1263, 1650,
             1827, 1851, 2387, 3050, 3160, 3288, 3302, 3416, 3718, 4077, 4705, 5030, 5846, 6280, 6931, 7737, 9970),
    'crash': (148, 295, 411, 423, 452, 517, 628, 667, 891, 971, 1389, 1795, 1811, 1942, 1985,
              2759, 2839, 2950, 3244, 3556, 3608, 3668, 4021, 4031, 4330, 5702, 7182, 8032, 11651),
    'china': (174, 326, 357, 409, 608, 728, 746, 763, 1017, 1207, 1237, 1288, 1403, 1432, 1456,
              1486, 1605, 1658, 1884, 2447, 2580, 2610, 4834, 4977, 5591, 7583, 7978, 11376),
}


def controls(params, name=None):
    """Validate per-stroke controls, including when only estimating a tail."""
    sound = params.get('sound') or name
    if 'cymbal_focus' in params:
        if sound is not None and sound not in NAMES:
            raise ValueError('cymbal_focus requires a ride, crash or china')
        unit(params['cymbal_focus'], 'cymbal_focus')
    if 'ride_position' in params:
        if sound is not None and sound not in ('ride', 'ride_bell'):
            raise ValueError('ride_position requires ride or ride_bell')
        unit(params['ride_position'], 'ride_position')
    if 'cymbal_choke' in params:
        if sound is not None and sound not in NAMES:
            raise ValueError('cymbal_choke requires a ride, crash or china')
        if not isinstance(params['cymbal_choke'], bool):
            raise ValueError('cymbal_choke must be boolean')


def _plate(art):
    return 'ride' if art == 'ride_bell' else art


def choke_times(events):
    """End beats at which a hand grabs each physical cymbal on this track."""
    times = {}
    for e in events:
        if e.param('cymbal_choke'):
            art = e.param('sound') or GM_DRUM_NAMES.get(round(e.pitch))
            times.setdefault(_plate(art), []).append(e.end)
    return {key: sorted(values) for key, values in times.items()}


def choke(wave, sr, after):
    """Damp ringing energy after contact, keeping the attack bit-identical."""
    if after >= len(wave):
        return wave
    n = min(len(wave)-after, max(1, round(sr*.075)))
    out = wave[:after+n].copy()
    out[after:] *= np.cos(np.linspace(0., np.pi/2, n))**4
    out[-1] = 0.
    return out


def earlier_grab(wave, event, times, tempo, ctx):
    """Apply another stroke's grab only to resonances already sounding."""
    art = event.param('sound') or GM_DRUM_NAMES.get(round(event.pitch))
    marks = times.get(_plate(art), ())
    j = bisect_right(marks, event.time)
    if j == len(marks) or (event.param('cymbal_choke') and marks[j] >= event.end):
        return wave
    return choke(wave, ctx.sr, ctx.samples(tempo.seconds(marks[j])-tempo.seconds(event.time)))


def _field(n, sr, rng, art, band, tune, stage):
    """Render a finite sinusoid bank in one inverse FFT, without looping.

    Fixed geometry selects resonant bins. A strike redraws amplitudes and
    phases. Only the stick and diffuse field have appreciable broadband
    power. The slow field becomes sparse as the stick noise recedes.
    """
    lo, hi = _EDGES[band:band+2]
    size = next_fast_len(max(n, 256), real=True)
    scale = size*tune/sr
    start, stop = max(1, int(np.ceil(lo*scale))), min(int(np.ceil(hi*scale)), int(.475*size))
    if start >= stop:
        return np.zeros(n)
    spectrum = np.zeros(size//2+1, dtype=complex)
    width = stop-start
    plate = _plate(art)
    fixed = np.random.default_rng(stable_seed('bronze', plate, band, stage))
    if stage < 2:
        # Densely spaced partials under the initial impact and the wash.
        count = stop-start
        bins = np.arange(start, stop)
        diffuse = rng.normal(size=count)+1j*rng.normal(size=count)
        diffuse /= np.linalg.norm(diffuse)
        slope = np.clip((.475-bins/size)/.035, 0., 1.)
        spectrum[start:stop] = diffuse*slope
    if stage or band < 8:
        # A family of stable inharmonic modes sits above a weaker cloud.
        centres = np.array([f for f in _CENTRES[plate] if lo <= f < hi], dtype=float)
        cloud = fixed.uniform(lo, hi, max(8, round((hi-lo)*(.11 if stage < 2 else .027))))
        poles = np.r_[centres, cloud]
        weights = np.r_[np.ones(len(centres)), fixed.uniform(.08, .28, len(cloud))]
        if art == 'ride_bell':
            weights[len(centres):] *= .34
            weights[poles == 1650.] *= 6.
        if art == 'ride':
            weights[poles == 1650.] *= 1.8
        spacing = fixed.uniform(1.7, 6., len(poles))
        hz = np.r_[poles, poles+spacing]
        levels = np.r_[weights, .42*weights]*rng.uniform(.73, 1.27, len(hz))
        levels /= np.linalg.norm(levels)
        bins = np.rint(hz*scale).astype(int)
        phase = np.exp(2j*np.pi*rng.random(len(hz)))
        keep = (bins >= start) & (bins < stop)
        brightness = np.clip((.475-hz*tune/sr)/.035, 0., 1.)
        amplitude = {'ride_bell': (1.25, 2.2, 1.), 'ride': (.78, 1.6, 1.),
                     'crash': (.70, 1.3, 1.), 'china': (.60, .85, 1.)}[art][stage]
        np.add.at(spectrum, bins[keep], (amplitude*phase*levels*brightness)[keep])
    norm = np.linalg.norm(spectrum[start:stop])
    if norm <= 1e-12:
        return np.zeros(n)
    # Normalize before applying the time envelope. Fade away bands that
    # only partly fit below Nyquist rather than folding them down.
    fraction = min(1., width/max(1., (hi-lo)*scale))
    return irfft(spectrum, n=size)[:n]*(size*np.sqrt(.5*fraction)/norm)


def _strike(sr, rng, art, vel, tune, decay, focus):
    attack, bloom, late = _STAGES[art]
    # Compensate for the broad-band envelope peaking after the local
    # modal rise on edge strokes. Keep the fitted slow losses unchanged.
    if art == 'crash':
        bloom *= .63
    elif art == 'china':
        bloom *= .55
    amount = np.clip((vel-.06)/.77, 0., 1.)
    table = np.asarray(_TABLE[art])
    gains = 10.**(((1.-amount)*table[:, :3]+amount*table[:, 3:6])/20.)
    # Keep the same random draws, mode grid and decay rates when sweeping
    # the colour. Attenuate the low bands before final peak normalization.
    colour = 10.**(focus*_FOCUS/20.)
    n = max(2, round(sr*RING_SECONDS*decay))
    y = np.zeros(n)
    for i, (stick, wash, ring) in enumerate(gains):
        if _EDGES[i]*tune >= sr*.475:
            break
        slow = table[i, 7]*np.log(10.)/20.
        fast = slow+table[i, 6]*np.log(10.)/20.
        for stage, (level, loss, rise) in enumerate(((stick, 1./attack, 0.), (wash, fast, bloom), (ring, slow, late))):
            if level < 1e-4:
                continue
            length = min(n, max(2, int(np.ceil(np.log(level/1.e-6)*sr*decay/loss))))
            t = np.arange(length)/(sr*decay)
            env = level*np.exp(-loss*t)
            if rise:
                env *= -np.expm1(-t/rise)
            field = _field(length, sr, rng, art, i, tune, stage)
            y[:length] += (env*field)*colour[i]
    return fade(y, sr, fade_in=.00035, fade_out=min(.45*decay, .45))


def bronze(sr, rng, art, vel, tune, decay, position=None, *, focus=0.):
    """0 strikes the ride bell, 1 the bow. Intermediate hits mix excitation power."""
    if art not in NAMES or not np.isfinite(tune) or tune <= 0. or not np.isfinite(decay) or decay <= 0.:
        raise ValueError('invalid cymbal or tuning')
    focus = unit(focus, 'cymbal_focus')
    if art not in ('ride', 'ride_bell'):
        if position is not None:
            raise ValueError('ride_position requires ride or ride_bell')
        return _strike(sr, rng, art, vel, tune, decay, focus)
    if position is None:
        position = float(art == 'ride')
    position = unit(position, 'ride_position')
    # Keep both end points phase-continuous when sweeping the strike position.
    bell_rng, bow_rng = (np.random.default_rng(s) for s in rng.integers(0, 2**63, size=2, dtype=np.uint64))
    if position in (0., 1.):
        return _strike(sr, bow_rng if position else bell_rng, 'ride' if position else 'ride_bell',
                       vel, tune, decay, focus)
    bell = _strike(sr, bell_rng, 'ride_bell', vel, tune, decay, focus)
    bow = _strike(sr, bow_rng, 'ride', vel, tune, decay, focus)
    return np.sqrt(1.-position)*bell+np.sqrt(position)*bow
