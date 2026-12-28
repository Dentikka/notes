"""Short diffuse side path for an acoustic guitar. No recorded responses."""

from functools import lru_cache

import numpy as np
from scipy.signal import butter, lfilter, oaconvolve, sosfilt


@lru_cache(maxsize=12)
def _reflections(sr):
    """Finite expansion of two all-pass delays after the direct pick.

    The onset and broad spectral tilt were chosen from Meta Steel single
    notes. The reflection times and phases are procedural. The all-pass
    sections scatter the attack without a strong comb in the side energy.
    """
    response = np.zeros(round(0.075 * sr))
    response[round(0.0052 * sr)] = 1.0
    for delay, feedback in ((0.00231, 0.48), (0.00373, -0.51)):
        step = round(delay * sr)
        scattered = -feedback * response
        weight = 1.0 - feedback**2
        for i in range(step, len(response), step):
            scattered[i:] += weight * response[:-i]
            weight *= feedback
        response = scattered
    # Keep the low air mode and most of the bass in the centre.
    hp = butter(1, 350.0, btype="highpass", fs=sr, output="sos")
    return 0.106 * sosfilt(hp, response)


def steel_side(wave, sr):
    """Side feed from the combined strings, including sympathetic ringing."""
    start = round(0.0052 * sr)
    if len(wave) <= start:
        return np.zeros_like(wave)
    side = np.zeros(len(wave))
    side[start:] = oaconvolve(wave[:-start], _reflections(sr)[start:])[: len(wave) - start]
    # A partial in phase with its reflection can pull an entire note to
    # one side. Remove the locally correlated part, keeping the diffuse
    # energy. Use only past samples, and bound the gain during rests.
    pole = np.exp(-1.0 / (0.025 * sr))
    power = lfilter([1.0 - pole], [1.0, -pole], wave * wave)
    cross = lfilter([1.0 - pole], [1.0, -pole], side * wave)
    side -= np.clip(cross / (power + 1.0e-14), -0.13, 0.13) * wave
    return side
