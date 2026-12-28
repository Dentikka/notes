"""Motion of a flexing pick and its effect on ringing electric guitar modes."""

import numpy as np

from notes.engine import electric_curves as curves
from notes.engine import round_pick
from notes.engine.dsp import filt

# Knots in partial number, open-string spatial order and frequency.
_POSITION = (1.0, 1.5, 2.0, 2.55, 3.2, 3.85, 4.6, 5.25, 5.9, 6.6, 7.4, 8.5, 9.7, 11.3, 13.0, 16.0, 20.0, 28.0, 40.0)
_H = (1.0, 2.0, 3.0, 5.0, 9.0)
_X = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0, 12.0, 16.0)
_F = np.geomspace(80.0, 6000.0, 12)
MAX_LEAD = 0.04


def _curve(values, knots, points):
    return np.interp(np.log(values), np.log(knots), points)


def pressure(h, wire, r, frequency, wide):
    """Residual modal level, slow loss and prompt lift in dB, dB/s and dB."""
    a = curves.WIDE_PRESSURE if wide else curves.ROUND_PRESSURE
    x = h * r
    fret = np.log2(r) - 0.75
    wire_h = 51 + 5 * wire
    wire_x = 81 + 10 * wire
    body = (
        2.3 * _curve(x, _POSITION, a[:19])
        + 1.6 * _curve(h, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0), a[19:27])
        + 2.3 * _curve(h * frequency, _F, a[27:39])
        + 1.9 * a[39 + wire]
        + 1.8 * fret * a[45 + wire]
        + 1.05 * _curve(h, _H, a[wire_h : wire_h + 5])
        + 1.35 * _curve(x, _X, a[wire_x : wire_x + 10])
    )
    loss = (
        3.0 * _curve(h, _H, a[141:146])
        + 3.8 * _curve(x, _X, a[146:156])
        + 4.0 * a[156 + wire]
        + 6.0 * fret * a[162 + wire]
        + 2.5 * a[168 + wire] * np.log(h)
    )
    lift = (
        3.5 * _curve(h, _H, a[174:179])
        + 3.0 * _curve(x, _X, a[179:189])
        + 2.0 * a[189 + wire]
        + 1.5 * a[195 + wire] * np.log(h)
    )
    taper = np.clip((16.0 - h) / 4.0, 0.0, 1.0) / np.hypot(1.0, (x / 15.0) ** 4)
    return taper * body, taper * loss, taper * lift


def differential(h, wire, r, frequency, wide):
    """Relative rotation, angular velocity and short relaxation of partials.

    All three terms vanish at order one. Taper rapidly past the low spatial
    orders where a small stiffness error can change the phase by many cycles.
    """
    a = curves.WIDE_MOTION if wide else curves.ROUND_MOTION
    x = h * r
    k = h - 1.0
    log_order = np.log(h)
    fret = np.log2(r) - 0.75
    wire_h = 39 + 5 * wire
    angle = k * (0.11 * a[wire] + 0.14 * a[6 + wire] * fret) + log_order * (
        0.30 * _curve(h, _H, a[12:17])
        + 0.21 * _curve(x, _X, a[17:27])
        + 0.24 * _curve(h * frequency, _F, a[27:39])
        + 0.09 * _curve(h, _H, a[wire_h : wire_h + 5])
    )
    stiffness = (round_pick.WIDE_STIFFNESS if wide else round_pick.STIFFNESS)[wire]
    spread = np.pi * frequency * h * stiffness * (h * h - 1.0) * r * r
    speed = (
        k * (0.45 * a[69 + wire] + 0.54 * fret * a[75 + wire])
        + log_order * (0.8 * _curve(h, _H, a[81:86]) + 0.85 * _curve(x, _X, a[86:96]))
        + spread * (0.12 * a[96 + wire] + 0.10 * fret * a[102 + wire])
    )
    slip = k * (0.27 * a[108 + wire] + 0.24 * fret * a[114 + wire]) + log_order * (
        0.3 * _curve(h, _H, a[120:125]) + 0.32 * _curve(x, _X, a[125:])
    )
    taper = np.clip((16.0 - h) / 4.0, 0.0, 1.0) / np.hypot(1.0, (x / 6.0) ** 5)
    return taper * angle, taper * speed, taper * slip


def preparation(n, sr, freq, wire, wide, rng, level, *, focus=0.):
    """Friction and string deflection while the pick is still in contact."""
    if n < 3 or not level:
        return np.zeros(n)
    t = (np.arange(n) - n) / sr
    # In a short preparation, retain the final part of the movement.
    u = np.exp(t / 0.020)
    spectrum = np.zeros(n)
    center = (
        (950.0, 970.0, 920.0, 810.0, 680.0, 425.0)[wire] if wide else (695.0, 530.0, 395.0, 388.0, 292.0, 240.0)[wire]
    )
    for h in range(1, 8):
        f = h * freq
        if f > 0.39 * sr:
            break
        weight = np.exp(-0.5 * (np.log2(f / center) / 0.86) ** 2)
        start = rng.uniform(-np.pi, np.pi)
        # The point touching the string moves as the pick flexes.
        bend = rng.uniform(-0.041, 0.023)
        spectrum += weight * np.sin(start + 2.0 * np.pi * f * (t + 0.02 * bend * (u - 1.0)))
    friction = filt(rng.normal(size=n), "bandpass", min(0.21 * sr, 1.25 * center), sr, 0.72)
    spectrum += 0.87 * friction
    spectral_rms = max(np.sqrt(np.mean(spectrum * spectrum)), 1.0e-6)
    contact = (0.126 if wire == 0 else 0.19) if wide else 0.081
    pluck = u * contact * spectrum / spectral_rms
    pluck += (0.145 if wide else -0.32) * np.exp(t / 0.00136)
    if focus:
        # Two contact scales: a quiet approach and rapid loading just
        # before release. Anchored to release even for a shortened lead.
        # Calibrated on 42 isolated EG-IPT dual-pickup notes (see dual_pickup).
        pluck *= 1.0 + 0.84 * focus * np.expm1(t / 0.0019)
    ramp = np.minimum(np.arange(n) / (sr * 0.008), 1.0) * np.minimum(np.arange(n - 1, -1, -1) / (sr * 0.00022), 1.0)
    return pluck * ramp * level


def treble(wire, hz, wide):
    """Early and settled modal changes in dB, indexed high E to low E.

    Smoothed from the even frets of two ToneTwist DI guitars. Above 6 kHz
    the recorded noise floor limits the usable late response. Only boost
    existing upper modes, tapering to zero before the 12.5 kHz cutoff.
    """
    knots = (1700, 2250, 2750, 3600, 4150, 5100, 6600, 8400, 11500)
    if wide:
        edge = (-2., -1., -2., -2., -1., -5.)[wire]
        air = (1., 5., 5., 6., 6., 8.)[wire]
        start = (0., .5, edge, edge, .5 * air, air, 9., 9., 0.)
        late = (0., 0., edge + 3., edge + 3., air, air + 6., 14., 12., 0.)
    else:
        edge = (0., 0., -1.6, -1.5, -2.5, -4.)[wire]
        air = (6., 1., 1., 4., 1., -4.)[wire]
        start = (0., 0., edge, edge, .5 * air, air, 10., 9., 0.)
        late = (0., 0., edge, edge, air, air + 2., 12., 11., 0.)
    return np.interp(hz, knots, start), np.interp(hz, knots, late)
