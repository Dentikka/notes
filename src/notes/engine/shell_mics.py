"""Synthetic overhead and room pairs for RockKit shells and contact snares.

Seven broadband levels and a delay per route from MuldjordKit 3,
Lars Muldjord, CC BY 4.0. Drum samples provided by DrumGizmo.org.
https://www.drumgizmo.org/wiki/doku.php?id=kits:muldjordkit
Impulse responses and phases are constructed entirely at render time.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import oaconvolve

from notes.engine.dsp import stable_seed
from notes.engine.effects.speaker import _minimum_phase
from notes.ir.gm import GM_DRUM_NAMES

# Delay in ms, then dB by octave region. OH L/R followed by room L/R.
# The same physical positions are reused across successive strikes.
ROUTES = {
    "snare": (
        (2, -15, -13, -9, 0, -2, -3, -2),
        (2, -15, -12, -8, -3, -4, -4, -2),
        (7, -4, -7, -6, 2, 4, 6, 4),
        (7, -5, -12, -9, 1, -2, -2, -3),
    ),
    "tom_hi": (
        (2, -15, -14, -10, -2, 0, -5, -8),
        (3, -18, -15, -12, -9, -8, -8, -8),
        (8, -2, -8, -4, 1, 4, 0, -5),
        (8, -3, -15, -13, -5, -6, -8, -13),
    ),
    "tom_mid": (
        (2, -16, -11, -4, -3, -7, -5, -6),
        (3, -16, -9, -5, -6, -9, -6, -4),
        (9, -4, 1, 2, -2, 2, 1, -2),
        (8, -5, -5, -6, -6, -5, -5, -8),
    ),
    "tom_lo": (
        (3, -22, -16, -8, -7, -4, -3, -2),
        (2, -12, -8, -2, -2, -3, -3, -6),
        (8, -3, -3, 1, -2, -1, 0, -3),
        (8, -1, -5, 1, -4, 2, 0, -4),
    ),
    "tom_floor": (
        (4, -21, -14, -10, -5, -3, -3, -3),
        (3, -10, -6, -3, -2, -2, -3, -4),
        (11, -6, -1, 7, 5, 0, -1, -5),
        (8, -6, -3, -2, 3, -1, -2, -7),
    ),
    "kick": (
        (3, -28, -16, 2, 6, -2, -12, -9),
        (4, -20, -13, 2, 3, -5, -15, -11),
        (8, -7, -2, 13, 11, 3, -6, -8),
        (8, -7, -4, 10, 11, 0, -11, -10),
    ),
}
LENGTH = 0.68
# Small stereo balance trims in dB. The kick is shared between the
# two pedal positions so only half the measured asymmetry is applied.
BALANCE = {
    'snare': (0., 0.),
    'tom_hi': (-.25, .16), 'tom_mid': (.84, .69), 'tom_lo': (.73, -.84),
    'tom_floor': (.92, 4.43), 'kick': (1.40, -.455)
}


@lru_cache(maxsize=40)
def paths(name, sr, room):
    """Minimum-phase colour, acoustic travel, early returns and diffuse sound."""
    n = round(LENGTH * sr)
    size = 1 << (max(4096, round(0.2 * sr)) - 1).bit_length()
    f = np.fft.rfftfreq(size, 1.0 / sr)
    centers = [12.0, 48.0, 110.0, 212.0, 490.0, 1350.0, 3715.0, 9480.0, 21500.0]
    channels = []
    for side in range(2):
        j = side + 2 * int(room)
        delay, *gain = ROUTES[name][j]
        first = round(delay * 0.001 * sr)
        level = np.interp(np.log2(np.maximum(1.0, f)), np.log2(centers), [-32.0, *gain, -32.0])
        color = _minimum_phase(10.0 ** (level / 20.0))[: round(0.085 * sr)]
        color[-round(0.012 * sr) :] *= np.linspace(1.0, 0.0, round(0.012 * sr)) ** 2
        rng = np.random.default_rng(stable_seed("drum-pair", name, j, sr))
        path = np.zeros(n)
        path[first] = 1.0
        for center, weight in ((0.0032, 0.23), (0.0061, -0.20), (0.011, 0.17), (0.016, 0.11), (0.025, -0.087)):
            at = first + round(sr * center * rng.uniform(0.78, 1.22))
            path[at] = weight if room else 0.48 * weight
        time = np.arange(n - first) / sr
        wash = rng.normal(size=len(time)) * np.exp(-time / (0.091 if room else 0.041))
        wash *= 1.0 - np.exp(-time / 0.009)
        wash *= (0.95 if room else 0.295) / np.linalg.norm(wash)
        path[first:] += wash
        path /= np.linalg.norm(path)
        kernel = oaconvolve(path, color)[:n]
        kernel[:first] = 0.0
        kernel[-round(0.04 * sr) :] *= np.linspace(1.0, 0.0, round(0.04 * sr))
        trim = BALANCE[name][int(room)]*(.5-side)
        channels.append(kernel*10.**(trim/20.))
    result = np.stack(channels)
    result.flags.writeable = False
    return result


def returns(x, sr, name, overheads, ambience):
    """Stereo wet signal only. Gain controls are linear amplitudes."""
    if name not in ROUTES or not len(x) or not (overheads or ambience):
        return None
    kernel = None
    if overheads:
        kernel = overheads * paths(name, sr, False)
    if ambience:
        room = ambience * paths(name, sr, True)
        kernel = room if kernel is None else kernel + room
    wet = oaconvolve(x[None, :], kernel, axes=-1)
    # Remove FFT roundoff before either acoustic arrival.
    for side in range(2):
        delay = ROUTES[name][side if overheads else side+2][0]
        wet[side,:round(.001*delay*sr)] = 0.
    return wet


def send(bus, start, wave, event, kit, sr):
    name = event.param("sound") or GM_DRUM_NAMES.get(int(round(event.pitch)))
    if name == "snare" and event.param("snare_model", kit.snare_model) == "legacy":
        return
    wet = returns(wave, sr, name, kit.shell_overheads, kit.shell_ambience)
    if wet is not None:
        count = min(wet.shape[1], bus.shape[1] - start)
        bus[:, start : start + count] += wet[:, :count]
