"""Frequency-dependent radiation and two decay regimes for a steel acoustic."""

import numpy as np

from notes.engine.steel import TOUCH
from notes.engine.steel_curves import LEVEL, LOSS, PROMPT, TAIL


def body_losses(frequencies, amounts=(1., 1., 1.)):
    """Extra loss rates in dB/s around the low air and plate resonances.

    Fit to isolated Meta Steel Guitar v1.0.1 plucks. The first two modes
    drain energy mostly during initial coupling, the third persists.
    """
    f = np.asarray(frequencies, dtype=float)
    air, top, tail = amounts
    prompt = air * 67.90 / (1. + ((f - 103.58) / 2.)**2) + top * 48.88 / (1. + ((f - 183.43) / 4.83)**2)
    slow = tail * 4.52 / (1. + ((f - 207.91) / 4.26)**2)
    # Avoid extrapolating the calibration to the high partials.
    taper = np.clip((310. - f) / 70., 0., 1.)
    return prompt * taper, slow * taper


def coupling_clocks(t, sustain):
    """Integrated losses with a smooth start after the initial radiation."""
    u = np.maximum(0., t / sustain - .07)
    u += .05 * np.expm1(-u / .05)
    return -.40 * np.expm1(-u / .40), u

_BRIDGE = (
    80.0,
    96.0,
    104.0,
    116.0,
    132.0,
    154.0,
    170.0,
    186.0,
    199.0,
    218.0,
    246.0,
    276.0,
    302.0,
    350.0,
    410.0,
    480.0,
    570.0,
    680.0,
    800.0,
    950.0,
    1150.0,
    1440.0,
    1840.0,
    2350.0,
    3100.0,
    4300.0,
    6400.0,
    8500.0,
)
_ORDER = (1.0, 2.0, 3.0, 4.0, 6.0, 9.0, 14.0, 20.0, 28.0)
_SPATIAL = (1.0, 1.45, 1.9, 2.4, 3.0, 3.7, 4.4, 5.2, 6.0, 7.0, 8.5, 10.0, 12.5, 16.0, 20.0, 26.0, 34.0)
_SHORT = (1.0, 2.0, 3.0, 5.0, 9.0, 16.0)
_MID = (110.0, 185.0, 270.0, 440.0, 730.0, 1200.0, 2000.0, 3500.0, 5900.0)


def _curve(x, knots, y):
    return np.interp(np.log(x), np.log(knots), y)


def voicing(h, wire, fret, f0, velocity):
    """Pressure at 55 ms, slow rate, initial excess and late rate relief.

    String numbers are zero based here, from high E to low E. Mode number
    and frequency follow the undispersed string. Fit only to resolved modes.
    """
    t = (min(fret, 20.0) - 8.0) / 12.0
    u = np.interp(velocity, TOUCH, (-1.0, 0.0, 1.0))
    frequency = f0 * h
    x = h * 2 ** (0.0761 * fret)

    def spatial(a, start):
        i = start + 6 * wire
        return _curve(h, _SHORT, a[i : i + 6])

    def transient(a):
        return (
            4.0 * _curve(frequency, _MID, a[:9])
            + 2.4 * _curve(h, _SHORT, a[9:15])
            + 2.7 * a[15 + wire]
            + 2.8 * t * a[21 + wire]
            + 2.4 * u * _curve(h, _SHORT, a[27:33])
            + 2.1 * u * a[33 + wire]
        )

    a = LEVEL
    body = (
        2.3 * _curve(frequency, _BRIDGE, a[:28])
        + 1.6 * _curve(h, _ORDER, a[28:37])
        + 1.35 * _curve(x, _SPATIAL, a[37:54])
        + 1.3 * a[54 + wire]
        + 1.55 * t * a[60 + wire]
        + 1.2 * spatial(a, 66)
        + u * (1.3 * _curve(frequency, _MID, a[102:111]) + 1.25 * _curve(h, _SHORT, a[111:117]) + 1.35 * a[117 + wire])
    )
    a = LOSS
    rate = (
        3.2 * _curve(frequency, _BRIDGE, a[:28])
        + 1.8 * _curve(h, _SHORT, a[28:34])
        + 1.6 * a[34 + wire]
        + 2.8 * t * a[40 + wire]
        + 1.9 * spatial(a, 46)
        + u * (1.8 * _curve(h, _SHORT, a[82:88]) + 1.4 * a[88 + wire])
        + 2.0 * _curve(frequency, _MID, a[94:103])
    )
    taper = np.clip((30.0 - h) / 6.0, 0.0, 1.0) * np.clip((10500.0 - frequency) / 2600.0, 0.0, 1.0)
    return (
        np.clip(body, -7.0, 7.0) * taper,
        np.clip(rate, -8.0, 8.0) * taper,
        np.clip(transient(PROMPT), -5.0, 7.0) * taper,
        0.48 * transient(TAIL) * taper,
    )
