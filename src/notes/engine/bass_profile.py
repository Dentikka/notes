"""Compact bass voicing by gesture. No note-specific or time-series data."""

from math import isfinite
from numbers import Real

import numpy as np

from notes.engine.bass import STYLES
from notes.engine.dsp import filt

# Ten harmonic gains, two shelf levels for each of attack and sustain,
# two short gain offsets and one late level. All relative, in dB.
SIZE = 17
LIMITS = (10.0,) * 10 + (14.0,) * 4 + (6.0, 4.0, 5.0)


def validate_profile(profile):
    if not isinstance(profile, (tuple, list)) or (len(profile) and len(profile) != len(STYLES)):
        raise ValueError("bass_profile requires five technique rows or an empty tuple")
    result = []
    for row in profile:
        if not isinstance(row, (tuple, list)) or len(row) != SIZE:
            raise ValueError("bass_profile requires 17 numbers per technique")
        for x, limit in zip(row, LIMITS, strict=True):
            if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) or abs(x) > limit:
                raise ValueError("invalid bass_profile gain")
        result.append(tuple(float(x) for x in row))
    return tuple(result)


def validate_string_voicing(rows):
    """Canonical sparse corrections indexed by technique and physical string."""
    if not isinstance(rows, (tuple, list)):
        raise ValueError("string_voicing expects a list of rows")
    result = {}
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 12:
            raise ValueError("string_voicing requires technique, string and ten gains")
        mode, wire, *gains = row
        if (not isinstance(mode, str) or mode not in STYLES or mode == 'mute'
                or type(wire) is not int or not 1 <= wire <= 4 or (mode, wire) in result):
            raise ValueError("string_voicing requires unique unmuted technique and string pairs")
        if any(isinstance(v, bool) or not isinstance(v, Real) or not -10 <= v <= 10 for v in gains):
            raise ValueError("string_voicing requires finite gains within ±10 dB")
        result[mode, wire] = (mode, wire, *map(float, gains))
    return tuple(sorted(result.values()))


def apply_profile(y, sr, row, legato):
    """Match the excitation colour and the sustained spectrum separately."""
    if not len(y) or not any(row[10:]):
        return y

    def colour(low, high):
        z = filt(y, "highshelf", 480.0, sr, 0.707, low)
        return filt(z, "highshelf", 1850.0, sr, 0.707, high - low)

    t = np.arange(len(y)) / sr
    held = colour(*row[12:14])
    if not legato:
        start = colour(*row[10:12])
        mix = np.clip((t - 0.05) / 0.085, 0.0, 1.0)
        held = start + (held - start) * mix**2 * (3.0 - 2.0 * mix)
    first, second, tail = row[14:]
    gain = np.interp(t, (0.0, 0.013, 0.032, 0.066, 0.136, 0.3, 1.08), (first, first, second, second, 0.0, 0.0, tail))
    if legato:
        gain[t < 0.136] = 0.0
    return held * np.exp(gain * (np.log(10.0) / 20.0))
