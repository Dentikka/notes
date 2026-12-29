"""A mono-compatible near pair for the hammer grand, before track effects."""

from functools import lru_cache

import numpy as np
from scipy.signal import oaconvolve


@lru_cache(maxsize=12)
def _quadrature(sr):
    # Odd FIR centred at zero so the channel sum has no filter latency.
    # Reverse the quadrature sign above the lower board modes. A fixed
    # sign for every partial would put the same channel ahead everywhere.
    half = round(0.019 * sr)
    i = np.arange(-half, half + 1)
    kernel = np.zeros(len(i))
    j = i[i != 0]
    kernel[i != 0] = (1.0 - 2.0 * np.cos(2.0 * np.pi * 205.0 * j / sr) + (-1.0) ** j) / (np.pi * j)
    return kernel * np.hanning(len(i))


def pair_profile(rows):
    """Canonical MIDI key, signed side position and early/late quadrature gain."""
    if not isinstance(rows, (tuple, list)) or len(rows) > 88:
        raise ValueError("pair_profile requires up to 88 rows")
    result = []
    for row in rows:
        if (not isinstance(row, (tuple, list)) or len(row) != 4
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                       for v in row)):
            raise ValueError("pair_profile requires numeric key, position, attack and tail")
        key, position, early, late = row
        if (not 21 <= key <= 108 or not -1 <= position <= 1 or not 0 <= early <= 2 or not 0 <= late <= 2
                or (result and key <= result[-1][0])):
            raise ValueError("invalid or unordered pair_profile")
        result.append(tuple(map(float, row)))
    return tuple(result)


def keyboard_side(wave, sr, key, spread=1.0, profile=()):
    """Signed side signal for a single key. The caller retains the mid.

    Smooth register trends drawn from isolated Salamander grand strikes
    (Alexander Holm, CC BY 3.0). Limit phase spread on the out-of-phase
    high notes. No recorded waveforms or measured phases are used.
    """
    if not len(wave):
        return np.zeros_like(wave)
    keys = (21.0, 33.0, 45.0, 57.0, 69.0, 81.0, 93.0, 105.0)
    position = spread * np.interp(key, keys, (-0.24, -0.22, -0.10, 0.055, 0.23, 0.27, 0.045, 0.01))
    attack = np.interp(key, keys, (0.49, 0.66, 0.53, 0.58, 0.69, 0.66, 0.75, 0.61))
    late = np.interp(key, keys, (0.33, 0.50, 0.41, 0.62, 0.77, 0.70, 0.46, 0.32))
    if profile:
        axis, positions, attacks, tails = zip(*profile, strict=True)
        position = spread*np.interp(key, axis, positions)
        attack = np.interp(key, axis, attacks)
        late = np.interp(key, axis, tails)
    # Smoothly rebalance the direct attack and ringing board. This filter
    # acts only inside the note, never before its onset or after its tail.
    t = np.arange(len(wave)) / sr
    width = late + (attack - late) * np.exp(-t / 0.32)
    quadrature = oaconvolve(wave, _quadrature(sr), mode="same")
    edge = min(len(wave) // 2, round(0.002 * sr))
    if edge:
        fade = np.linspace(0.0, 1.0, edge)
        quadrature[:edge] *= fade
        quadrature[-edge:] *= fade[::-1]
    return position * wave + width * quadrature
