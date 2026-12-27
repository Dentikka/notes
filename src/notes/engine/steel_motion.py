"""Excitation, tension relaxation and damping of picked steel strings.

Numerical controls fitted to isolated Meta Steel Guitar v1.0.1 notes
(CC0). All tables run from high E to low E, without sampled phases.
"""

from __future__ import annotations

import numpy as np

from notes.engine.steel import TOUCH

# Initial pitch elevation (cents) of each component, then its time
# constant (s). The other tables describe pressure and decay in dB.
_FAST = (
    (0.00, 1.16, 3.96),
    (0.00, 1.15, 6.31),
    (0.49, 0.44, 0.55),
    (0.59, 0.88, 1.62),
    (0.96, 1.92, 2.60),
    (2.36, 1.58, 3.50),
)
_SLOW = (
    (0.00, 0.19, 1.92),
    (1.67, 1.84, 3.67),
    (0.00, 0.18, 1.74),
    (0.00, 0.00, 2.72),
    (0.28, 0.22, 3.35),
    (0.00, 0.58, 3.91),
)
_TIMES = (0.1025, 0.5926)
_GAIN = (
    (-0.19, 0.79, -0.60, 0.33, 0.46, -0.46, -0.98, 0.09),
    (-0.92, 0.54, 0.70, 0.75, -0.76, -0.90, 0.41, -0.11),
    (-0.33, -0.96, 1.39, -0.44, 0.17, -0.16, -0.37, 0.57),
    (-0.39, -1.08, 1.56, 0.40, 1.13, -0.41, 0.23, 1.65),
    (-0.08, -0.96, -0.07, 1.49, 0.37, 0.21, 0.40, 0.51),
    (0.55, -0.59, -0.65, 0.86, 0.77, 0.06, 0.46, 0.13),
)
_TOUCH = (
    (0.18, -0.77, -0.90, -1.11, -0.51, -1.09, -0.75, -0.77),
    (-0.55, -0.42, -0.72, -0.56, -0.73, -0.72, -0.68, -1.41),
    (-0.07, 0.69, -0.09, -0.16, -0.71, -0.62, -0.83, -1.70),
    (0.10, 0.61, -0.04, -0.32, 0.02, -0.64, -0.76, -1.52),
    (-0.26, -0.07, -0.11, 0.10, 0.37, -0.32, -0.30, -1.04),
    (-0.73, -0.22, 0.24, -0.09, -0.38, 0.38, -0.31, -0.26),
)
_DECAY = (
    (-0.07, 0.05, 0.13, 0.38),
    (-0.95, 0.76, 0.64, 0.52),
    (-0.95, -0.27, 0.06, 0.60),
    (-0.80, -0.53, -0.33, 0.30),
    (-0.57, -1.76, 0.56, -0.37),
    (-0.27, 1.16, -0.88, -0.97),
)
_LIFT = (
    (2.81, 0.43, 0.36, -1.93),
    (0.89, 2.32, 0.65, -2.62),
    (-0.11, -0.63, -0.81, -1.26),
    (-1.42, -2.89, -1.59, -1.77),
    (-1.45, -1.26, 0.14, -2.03),
    (-1.21, 1.39, -2.56, -2.15),
)
_ANGLE = (
    (-0.11, 0.17, 0.00, -0.01, -0.56, -0.52),
    (-1.79, -0.61, -0.91, -0.83, -0.46, -0.23),
)


def pitch_offset(t, wire, velocity, *, attack_cents=None):
    """Excess tension falls as the vibrating string loses energy.

    The sustained pitch belongs to the score. No tuning error of the
    reference instrument is imported. Return semitones, like pitch_curve.
    """
    fast = np.interp(velocity, TOUCH, _FAST[wire]) if attack_cents is None else attack_cents
    slow = np.interp(velocity, TOUCH, _SLOW[wire])
    excitation = min(1.0, velocity / TOUCH[0]) ** 2
    return 0.01 * excitation * (fast * np.exp(-t / _TIMES[0]) + slow * np.exp(-t / _TIMES[1]))


def finite_pluck(h, wire, fret, position, velocity, jitter):
    """Average squared pluck displacement across a finite picking region."""
    stretch = 2.0 ** (0.0761 * fret)
    point = np.clip(position * stretch + jitter, 0.01, 0.88)
    spread = 0.965 * np.exp(-2.0 * np.square(0.027 * np.pi * h * stretch))
    db = 10.0 * np.log10(1.0 - spread * np.cos(2.0 * np.pi * h * point))
    order = np.minimum(7, h.astype(int) - 1)
    touch = np.interp(velocity, TOUCH, (-1.0, 0.0, 1.0))
    db += np.asarray(_GAIN[wire])[order] + touch * np.asarray(_TOUCH[wire])[order]
    return np.sin(np.pi * h * point), db


def adjust_losses(h, wire, fret, rate, lift, amount):
    """Alter early and sustained losses around the same 55 ms pressure."""
    slot = np.minimum(h.astype(int) - 1, 3)
    position = (fret - 8.0) / 12.0
    change = np.asarray(_DECAY[wire])[slot] + position * _ANGLE[0][wire]
    attack = np.asarray(_LIFT[wire])[slot] + position * _ANGLE[1][wire]
    return np.maximum(3.0, rate + amount * change), np.clip(lift + amount * attack, -3.0, 16.0)
