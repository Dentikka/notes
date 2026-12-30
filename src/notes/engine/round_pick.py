"""An effective middle pickup and finite-width release for ringing strings.

Numerical gains and decay rates fit to IDMT-GTR2 single notes in ToneTwist
AFx by Marco Comunità, https://zenodo.org/records/10455730. No recorded
signals, filter kernels, or phase tables. All arrays run high E to low E.
"""

from __future__ import annotations

import numpy as np

from notes.engine.dsp import filt, vel_gain

STIFFNESS = (11.75e-6, 33.72e-6, 88.71e-6, 58.0e-6, 112.03e-6, 170.13e-6)
OPEN_LEVEL = (-19.1534, -22.0731, -22.2225, -18.3257, -20.3605, -22.8128)
REGISTER = (0.6644, 4.8126, 4.2509, 1.2816, 2.0998, 3.9321)
LOSS = (16.1018, 11.3794, 11.2532, 7.723, 6.3166, 10.2945)
MAGNET = 0.155595
RELEASE = 0.151568
WIDE_STIFFNESS = (22.25e-6, 57.34e-6, 146.89e-6, 87.44e-6, 112.42e-6, 188.90e-6)
_WIDE_LEVEL = (-19.9594, -23.4192, -23.0598, -24.3670, -22.6890, -24.5646)
_WIDE_REGISTER = (2.33678, 4.09836, 2.06813, 4.41070, 3.97500, 5.74101)
_WIDE_LOSS = (7.2751, 4.3216, 7.68515, 3.2733, 4.32879, 7.20429)


def modes(i, h, ratio, hz, position, pick, touch):
    """Project the pluck and pickup onto the shortened string.

    The pickup stays fixed in space. The picking hand follows a small
    fraction of the fret shift. Averaging over a finite pick width
    limits the depth of the moving notches, even for a sharp release.
    """
    magnet = MAGNET if position is None else position
    point = RELEASE if pick is None else pick
    r = ratio**0.91658
    a = np.sin(np.pi * h * min(0.965, magnet * ratio))
    b = np.sin(np.pi * h * min(0.92, point * r))
    spread = np.exp(-2.0 * np.square(0.01669 * np.pi * h * r))
    power = (a * a + 0.32**2) * (spread * b * b + 0.5 * (1.0 - spread))
    db = 10.0 * np.log10(np.maximum(1.0e-14, power)) + OPEN_LEVEL[i] + REGISTER[i] * np.log2(ratio)
    db -= 15.4711 * np.log10(h) + 3.36466 * np.log10(1.0 + (h * ratio / 6.64221) ** 7)
    db -= 16.1485 * np.log10(1.0 + (h * hz / 2400.0) ** 4)
    db += 5.5 * touch * np.log2(h)
    # The fit uses power in the positive FFT bins (A**2/4 for a sine).
    # Instrument level and velocity still act in the final stage.
    amp = 2.0 * 10.0 ** (db / 20.0) / (1.72 * 0.30 * vel_gain(0.75))
    slope = LOSS[i] + 0.93677 * (h - 1.0) ** 1.15655 * ratio**1.83283
    lift = np.minimum(4.0, 1.4 * np.log2(h))
    return np.copysign(amp, a * b), slope, lift, 0.0175


def wide_modes(i, h, ratio, hz, position, pick, touch):
    """Two sensing regions with finite rejection where they cancel.

    The sum of two equidistant sinusoidal mode samples gives the cosine
    factor. These are effective distances; the physical pickup setting
    is unspecified in the original annotations.
    """
    x = h * ratio
    r = ratio**0.697909
    center = 0.177616 if position is None else position
    point = 0.130382 if pick is None else pick
    a = np.sin(np.pi * h * min(0.965, center * ratio))
    b = np.sin(np.pi * h * min(0.92, point * r))
    pair = np.cos(0.5 * np.pi * 0.063685 * x)
    spread = np.exp(-2.0 * np.square(0.039682 * np.pi * h * r))
    power = (a * a + 0.32**2) * (spread * b * b + 0.5 * (1.0 - spread)) * (pair * pair + 0.03141**2)
    db = 10.0 * np.log10(np.maximum(1.0e-14, power)) + _WIDE_LEVEL[i] + _WIDE_REGISTER[i] * np.log2(ratio)
    db -= 8.5078 * np.log10(h) + 16.87225 * np.log10(1.0 + (x / 14.2735) ** 6.58065)
    db -= 16.84015 * np.log10(1.0 + (h * hz / 2400.0) ** 4)
    db += 5.5 * touch * np.log2(h)
    amp = 2.0 * 10.0 ** (db / 20.0) / (1.72 * 0.30 * vel_gain(0.75))
    slope = _WIDE_LOSS[i] + 0.128 * (h - 1.0) ** 1.70682 * ratio**2.645396 + 6.49555 * (hz * h / 1000.0) ** 1.55
    lift = np.minimum(4.0, 1.4 * np.log2(h))
    return -np.copysign(amp, a * b * pair), slope, lift, 0.012


def wide_colour(wire, hz, amount):
    """Relative modal pickup gain. Rows run from the high E to the low E.

    Smooth residuals from even frets in the second IDMT pass. Keep the
    low end and contact noise independent of this upper-mid correction.
    """
    curve = (
        (0., 0., 0., 2.4, -5.8, -5., 1.8, 0.),
        (0., 0., 0., -1.7, -5., -4., 1., 0.),
        (0., 0., .4, -2.7, -4., -3., 1., 0.),
        (0., 0., .6, .6, -1., -1., .4, 0.),
        (0., .5, 1.7, .4, -2.5, -2., 0., 0.),
        (0., 1.8, -.8, 1.4, -1., -.5, 0., 0.),
    )[wire]
    offset = np.interp(hz, (480., 720., 1140., 1670., 2230., 2870., 3730., 5300.), curve)
    return 10.**(amount*offset/20.)


def split_ratio(wire, order, frequency, ratio, amount):
    """Lift very slow polarization beats on the first eight modes.

    Lower wound strings have smaller residual excursions. Preserve the
    sign and scatter of the original split, with a relative bound for
    low fundamentals. The ratio follows the string through a bend.
    """
    floor = (.72, 1., 1.37, 1.72, 1.95, 2.15, 2.2, 2.25)[order-1]
    floor *= (.93, .95, 1.15, 1., .83, .72)[wire]
    delta = ratio-1.
    split = min(.0045, np.hypot(delta, floor/frequency))
    return ratio+amount*np.copysign(split-abs(delta), delta)


def motion(h, ratio, *, wide=False):
    """Analytic differential phase at release and during tension relaxation.

    Only relative motion matters. Order one has exactly zero correction.
    The roll-off above order ten bounds extrapolation beyond the fitted
    partials. The parameters are shared across pitches and all six strings.
    """
    u = ratio - 1.0
    strength = np.clip((15.0 - h) / 5.0, 0.0, 1.0)
    k = (h - 1.0) * strength
    if wide:
        angle = k * (
            -0.08604
            + 0.10748 * np.exp(-u / 0.06)
            - 0.21134 * u
            - 0.00339 * (h - 2.0)
            + 0.20886 * (h * ratio / 6.0) ** 2
        )
        slip = k * (-0.04246 + 0.11315 * u - 0.54026 * u**1.37811 / h)
        return angle, slip, 1.82425 * k
    angle = k * (
        0.26705 + 0.21191 * np.exp(-u / 0.06) - 0.09665 * u - 0.01339 * (h - 2.0) - 0.05443 * (h * ratio / 6.0) ** 2
    )
    slip = k * (-0.03677 - 0.1277 * u - 0.72522 * u**1.83769 / h)
    return angle, slip, -0.85693 * k


def contact_noise(n, sr, i, rng):
    """Brief scrape, more damped by the lower strings' windings."""
    k = min(n, round(0.065 * sr))
    if not k:
        return np.empty(0)
    t = np.arange(k) / sr
    x = rng.normal(size=k) * np.sqrt(sr / 48000.0)
    x = filt(x, "highpass", min(900.0, sr * 0.18), sr, 0.7)
    x = filt(x, "lowpass", min(2180.0, sr * 0.27), sr, 0.66)
    return (0.16, 0.13, 0.11, 0.08, 0.056, 0.042)[i] * x * np.exp(-t / 0.012)
