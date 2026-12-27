"""Shared radiation, per-string loss and excitation for a nylon-strung guitar.

The model is linear in dB over a small set of smooth basis functions.
It requires no recorded signals, measured phases or impulse responses.
"""

from __future__ import annotations

import numpy as np

from notes.engine.steel import _spline

FREQUENCIES = (
    78,
    86,
    96,
    109,
    121,
    136,
    149,
    164,
    177,
    188,
    198,
    211,
    228,
    242,
    258,
    278,
    303,
    327,
    346,
    365,
    393,
    418,
    449,
    482,
    522,
    578,
    642,
    719,
    815,
    925,
    1080,
    1270,
    1470,
    1720,
    2050,
    2430,
    2920,
    3550,
    4280,
    5260,
    6460,
    8020,
    10200,
    12500,
)
ORDER = (1, 2, 3, 4, 5, 7, 10, 14, 20, 29, 44)
STIFFNESS = np.array((23.0, 61.0, 73.0, 12.2, 11.8, 17.9)) * 1.0e-6
FRET_POWER = np.array((2.19, 1.63, 2.22, 1.57, 1.69, 1.68))
EARLY = 0.121
ANCHOR = 0.045


def design(string, fret, f0, h, finger, hard):
    """The same physical string and soundboard respond to all articulations."""
    f = f0 * h
    w = np.eye(6)[string]
    pos = (fret - 9.0) / 10.0
    harm = np.log2(h)
    high = np.minimum(2.0, f / 3500.0)
    body = _spline(f, FREQUENCIES)
    shape = _spline(h, ORDER)
    p = finger[:, None]
    q = hard[:, None]
    low = np.minimum(harm, 3.0)[:, None] / 3.0
    register = pos[:, None]
    fn = _spline(f, (80, 185, 320, 520, 950, 1650, 2900, 5300, 9400))
    pressure = np.column_stack(
        [
            body,
            shape,
            p * shape,
            q * shape,
            w,
            w * register,
            w * low,
            w * register * low,
            w * p,
            w * q,
            w * register * p,
            w * register * q,
            p * fn,
            q * fn,
            low * register,
            high,
        ]
    )
    rate = np.column_stack(
        [w, w * register, w * low, fn, high, high * pos, harm, finger, hard, high * finger, high * hard]
    )
    front = np.column_stack([w, w * low, high, shape, fn, finger, hard, low * register, finger * high, hard * high])
    return pressure, rate, front


# Meta Nylon Guitar v1.0.1, CC0. Regression on the calibration pitches in
# tools/nylon_audit.py. Numeric coefficients only, ordered high E to low E.
# fmt: off

PRESSURE = np.array([
    -10.25918, -15.51559, -4.51734, 1.03745, 1.73213, 3.60636, 5.58812, 6.08061,
    1.89924, 10.21379, -9.80980, 18.25509, -2.59821, -3.98698, -1.81979, -6.92243,
    -0.77990, -3.24444, -8.23256, -8.57833, -2.86438, 6.94029, -5.29475, -3.23108,
    -14.95772, -6.08911, -11.07131, -13.24711, -14.78180, -20.19382, -7.60649, -11.22853,
    -13.77216, -11.99146, -12.36404, -7.77182, -9.58025, -9.45044, -5.89519, -3.00476,
    4.18604, 4.99415, -4.07258, -0.13226, -12.70386, -13.22030, -11.94316, -9.55208,
    -8.93861, -6.89686, -7.37545, -5.14576, -6.06015, -1.76771, 0.26569, 0.44680,
    1.72756, 0.60208, -2.33960, -1.60555, -1.33216, -1.68656, -4.05688, -2.53918,
    -5.46648, -0.49275, -1.11196, 0.26773, 2.15946, 1.09111, 1.33274, 2.69009,
    3.21851, 3.26803, 4.44482, 3.17463, 1.58161, -13.27855, -11.81473, -11.58366,
    -12.65710, -17.76149, -16.24272, 2.37830, 7.98130, 1.22902, 6.79854, 5.87724,
    2.12376, -0.24702, -9.04371, -13.55288, -10.17167, -9.20565, -13.71738, 1.94668,
    -0.41714, -0.91375, -0.75535, -2.22822, 3.46460, -5.44921, -2.58890, -0.46043,
    -4.53601, -1.71359, -1.99458, 5.52273, 2.78963, 3.42845, 2.59842, 4.43378,
    3.34378, -6.46312, -4.18190, -1.42146, -4.30539, 0.14699, -2.86575, 2.87811,
    -0.39764, 1.48824, 0.59124, 2.76214, 0.46479, 8.60687, 3.82627, 0.04715,
    -4.59355, -7.80912, -8.56321, -4.85336, -1.85232, -1.55144, -2.29787, 1.09783,
    0.38088, 0.95755, 1.07444, 2.69258, 4.86054, 7.97709, 5.37374, 1.09682,
    -27.65263,
])

RATE = np.array([
    14.22241, 10.68918, 8.73829, 3.54724, 3.05150, 3.15478, 5.84049, 8.01810,
    8.22369, 4.88346, 3.02381, 4.59879, 0.21360, 2.06821, 2.24839, -4.08805,
    -5.71538, -5.83247, -3.10860, 16.10632, 1.70589, 6.85182, 5.02307, 9.66458,
    12.81260, 2.14771, -7.80000, 1.89676, 4.69076, 3.33961, 0.51475, -0.69547,
    -4.69666, 4.83783,
])

ATTACK = np.array([
    2.41715, 0.85837, 2.82652, 0.75840, 0.67854, 3.58851, 1.09357, 2.58285,
    6.10332, -1.68040, -0.77365, -0.25558, 13.03749, 2.49340, 1.25541, 3.19017,
    1.55086, -0.85899, 1.33895, -0.83210, 0.35726, -0.42723, 3.00466, 0.05511,
    -1.08579, 4.89259, -3.57929, 1.06791, 2.20980, -1.33746, 1.75495, 5.19082,
    2.01397, -1.15561, 0.09412, 4.94659, -0.12847, 4.16985,
])
# fmt: on
for _data in (STIFFNESS, FRET_POWER, PRESSURE, RATE, ATTACK):
    _data.flags.writeable = False


def modal_response(i, fret, f0, velocity, finger, sr):
    """Fretted harmonics with a common body and a touch-dependent attack."""
    h = np.arange(1.0, 65.0)
    b = STIFFNESS[i] * np.exp2(FRET_POWER[i] * fret / 12.0)
    freq = f0 * h * np.sqrt((1.0 + b * h * h) / (1.0 + b))
    take = freq < min(14000.0, 0.47 * sr)
    h, freq = h[take], freq[take]
    hard = 0.0 if finger else np.clip((velocity - 0.60) / 0.3, 0.0, 1.0)
    args = (np.full(h.shape, i), np.full(h.shape, fret), f0, h, np.full(h.shape, float(finger)))
    magnitudes, loss, front = design(*args, np.full(h.shape, hard))
    level = magnitudes @ PRESSURE
    mid = level
    if hard:
        mid = design(*args, np.zeros_like(h))[0] @ PRESSURE
        level = np.maximum(level, mid + hard * 1.5)
    # The finger layer has one observed dynamic. Outside the measured
    # range, scale force and change the spectral slope continuously.
    anchor = 0.60 if finger else np.clip(velocity, 0.60, 0.90)
    change = 30.0 * np.log10(max(velocity, 1.0e-6) / anchor)
    level = level + change * (1.0 + 0.07 * np.minimum(np.log2(h), 4.0))
    level -= 18.0 * np.maximum(0.0, np.log2(h / 32.0)) + 18.0 * np.maximum(0.0, np.log2(freq / 9100.0))
    rate = np.clip(loss @ RATE, 3.8, 130.0)
    impulse = np.clip(front @ ATTACK, -2.5, 35.0)
    total = 10.0 * np.log10(max(np.sum(10.0 ** (mid / 10.0)), 1.0e-12))
    trim = np.clip(-32.0 - total, -6.0, 14.0)
    return h, freq, level, rate, impulse, trim


def hand_sound(n, sr, wire, finger, velocity, contact, rng):
    """Separate low plate and air motion from the short scrape.

    The winding produces a longer, lower-frequency scrape. The free modes
    are tied to the box, so their frequencies do not move with the fingers.
    """
    from notes.engine.dsp import filt

    n = min(n, round(0.67 * sr))
    t = np.arange(n) / sr
    y = np.zeros(n)
    if n < 2 or not contact:
        return y
    hard = 0.0 if finger else np.clip((velocity - 0.60) / 0.30, 0.0, 1.0)
    bass = float(wire >= 3)
    force = (velocity / (0.6 if finger else np.clip(velocity, 0.6, 0.9))) ** 1.25

    def pressure(soft, light, strong):
        return 10.0 ** ((soft if finger else light + (strong - light) * hard) / 20.0)

    a = pressure(-43.0, -53.0, -43.0) * (1.0 + 0.85 * bass)
    b = pressure(-35.0, -39.0, -32.0) * (1.0 + 0.69 * bass)
    center = rng.uniform(0.003, 0.007)
    for f, level, tau in (
        (96.0, a, 0.13),
        (187.0, b, 0.031),
        (258.0, b * 0.22, 0.019),
        (336.0, b * 0.11, 0.013),
        (418.0, b * 0.18, 0.017),
    ):
        phase = rng.normal(0.0, 0.52)
        y += level * np.exp(-t / tau) * np.sin(2 * np.pi * f * (t - center) + phase)
    y *= 1.0 - np.exp(-t / 0.0024)
    m = min(n, round(0.33 * sr))
    noise = rng.normal(size=m) * np.sqrt(sr / 48000.0)
    u = t[:m]
    thump = filt(noise, "bandpass", min(840.0, 0.25 * sr), sr, 0.86)
    friction = filt(noise, "highpass", min(2450.0, 0.25 * sr), sr, 0.72)
    friction = filt(friction, "lowpass", min(8500.0, 0.41 * sr), sr, 0.67)
    grain = filt(noise, "bandpass", min(3350.0, 0.34 * sr), sr, 2.0)
    burst = pressure(-48.0, -40.0, -29.0) * thump * np.exp(-u / 0.012)
    burst += pressure(-57.0, -48.0, -29.0) * friction * np.exp(-u / 0.021)
    if bass:
        burst += pressure(-58.0, -48.0, -32.0) * grain * (1.0 - np.exp(-u / 0.009)) * np.exp(-u / 0.070)
    y[:m] += burst * (1.0 - np.exp(-u / 0.00056))
    return y * contact * force


def preparation(sr, seconds, f0, velocity, pressure, rng):
    """Quiet loading of the string and soundboard before the scored release."""
    n = round(sr * seconds)
    if n < 3:
        return None
    t = np.arange(n) / sr
    z = 0.47 * np.sin(2 * np.pi * 96.0 * t + rng.uniform(-np.pi, np.pi))
    z += np.sin(2 * np.pi * 187.0 * t + rng.uniform(-np.pi, np.pi))
    z += 0.55 * np.sin(2 * np.pi * min(f0, 0.39 * sr) * t + rng.uniform(-np.pi, np.pi))
    z *= np.sin(np.pi * t / t[-1]) * (0.78 + 0.48 * t / seconds)
    return z * (0.016 + 0.015 * velocity) * pressure
