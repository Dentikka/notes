"""An independent key return for the hammer piano.

Modal frequency groups estimated from Alexander Holm's Salamander Grand
Piano V3 release sounds (CC BY 3.0). Contact timing and relative playback
level use MAPS Disklavier NO notes. No recorded phases, samples or impulse
responses are used by the renderer.
"""

from __future__ import annotations

import numpy as np

LENGTH = 0.42
# Low / high register band powers in dB. The return click excites the
# higher bands first, then a later knock couples into the low frame modes.
_GROUPS = (
    ((42.0, 54.0, 63.0, 71.0), -16.0, -21.0, 0.076, 0.046),
    ((81.0, 89.0, 99.0, 108.0, 121.0, 128.0), -5.3, -5.0, 0.063, 0.040),
    ((148.0, 156.0, 171.0, 181.0, 195.0, 202.0, 219.0), -3.8, -3.9, 0.055, 0.036),
    ((235.0, 254.0, 268.0, 293.0, 322.0, 349.0), -12.0, -10.0, 0.049, 0.030),
    ((380.0, 417.0, 448.0, 476.0, 508.0, 536.0), -12.5, -13.0, 0.025, 0.027),
    ((569.0, 602.0, 646.0, 698.0, 716.0, 757.0, 819.0), -16.0, -17.0, 0.016, 0.023),
    ((854.0, 918.0, 960.0, 1020.0, 1070.0, 1140.0, 1215.0), -20.0, -17.5, 0.012, 0.014),
    ((1310.0, 1355.0, 1480.0, 1520.0, 1690.0, 1750.0), -28.0, -26.0, 0.010, 0.012),
    ((1900.0, 2040.0, 2150.0, 2290.0, 2470.0, 2680.0), -35.0, -33.0, 0.008, 0.011),
    ((2840.0, 3030.0, 3260.0, 3500.0, 3690.0, 3970.0), -41.0, -40.0, 0.007, 0.010),
    ((4300.0, 4670.0, 5040.0, 5380.0, 5880.0, 6230.0), -51.0, -50.0, 0.006, 0.010),
    ((6710.0, 7330.0, 7950.0, 8940.0, 9700.0, 10500.0), -60.0, -60.0, 0.005, 0.009),
)


def control(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not 0.0 <= value <= 3.0
    ):
        raise ValueError("key_return must be finite in [0,3]")
    return float(value)


def key_noise(pitch, velocity, sr, rng):
    """Frame vibration following one physical key-up, independent of CC64."""
    y = np.zeros(round(LENGTH * sr))
    if velocity <= 0:
        return y
    treble = np.clip((pitch - 42.0) / 45.0, 0.0, 1.0)
    drift = rng.uniform(-0.003, 0.003)
    lag = rng.uniform(0.83, 1.14) * (0.86 + 0.29 * treble)
    for freqs, low, high, start, tau in _GROUPS:
        left = max(0, round(sr * (lag * start + drift)))
        count = min(len(y) - left, round(sr * 9 * tau))
        t = np.arange(count) / sr
        band = np.zeros(count)
        for f in freqs:
            if f > 0.46 * sr:
                continue
            # A common frame with weak variation in transfer at each key.
            w = 2 * np.pi * f * rng.uniform(0.99, 1.01)
            phase = rng.uniform(-np.pi, np.pi)
            gain = (1.0 + 0.27 * np.cos(f * 0.074 + pitch * 0.142)) * rng.uniform(0.65, 1.35)
            band += gain * np.sin(w * t + phase)
        shape = (1.0 - np.exp(-t / (0.33 * tau))) ** 2 * np.exp(-t / tau)
        if start <= 0.025:
            # A brief stop followed by the settling action. The latter is
            # spread in time, so the first click remains the sharper one.
            settle = np.maximum(0., t - lag * (0.029 if start == 0.025 else 0.041))
            second = (1.0 - np.exp(-settle / (0.65 * tau))) ** 2 * np.exp(-settle / (1.8 * tau))
            shape = 0.72 * shape + second
        shape *= np.clip((count - 1 - np.arange(count)) / (0.004 * sr), 0.0, 1.0)
        band *= shape
        power = low + treble * (high - low)
        # Normalize energy of this analytic mode cluster across sample rates.
        scale = np.sqrt(np.sum(band**2) / sr)
        if scale > 1.0e-10:
            y[left : left + count] += band * (10.0 ** (power / 20.0) / scale)
    # A quiet keystroke still returns, with a bound near velocity zero.
    speed = min(1.0, velocity / 0.095) * (0.91 + 0.15 * velocity)
    return y * speed * 0.000167


def add_return(wave, v, ctx, rng, level):
    if not level or not v.vel or not np.any(wave):
        return wave
    noise = key_noise(v.pitch, v.vel, ctx.sr, rng)
    start = ctx.samples(v.dur)
    if start + len(noise) > len(wave):
        wave = np.pad(wave, (0, start + len(noise) - len(wave)))
    wave[start : start + len(noise)] += level * noise
    return wave
