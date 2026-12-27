"""Parametric change of sensing position and string colour for a DI guitar."""

from dataclasses import astuple, dataclass, fields
from numbers import Real

import numpy as np


@dataclass(frozen=True, kw_only=True)
class PickupLayout:
    """Relative to open length, from bridge to nut.

    The sensing centre and spacing are effective parameters. A coil pair
    has a cosine comb, a single site has zero spacing. Level changes are
    relative to the reference voicing. They act on the string, not on the
    preamp. The same twelve numbers apply across strings and frets.
    """

    position: float
    spacing: float
    point: float
    width: float
    floor: float
    follow: float
    tilt: float
    roll: float
    air: float
    speed: float
    damping: float
    early: float

    def __post_init__(self):
        for (lo, hi), field in zip(BOUNDS, fields(self), strict=True):
            x = getattr(self, field.name)
            if isinstance(x, bool) or not isinstance(x, Real) or not lo <= x <= hi:
                raise ValueError(f"layout {field.name} must be in [{lo}, {hi}]")
            object.__setattr__(self, field.name, float(x))
        if self.spacing >= 2.0 * self.position:
            raise ValueError("pickup must lie on the string")

    def at(self, h, ratio, frequency, wide, pickup, pick):
        v = list(astuple(self))
        if pickup is not None:
            v[0] = pickup
        if pick is not None:
            v[2] = pick
        if v[1] >= 2.0 * v[0]:
            raise ValueError("pickup override incompatible with layout spacing")
        return gains(v, h, ratio, frequency, wide)


BOUNDS = (
    (0.032, 0.315),
    (0.0, 0.266),
    (0.055, 0.315),
    (0.005, 0.095),
    (0.038, 0.72),
    (0.34, 1.3),
    (-8.0, 10.0),
    (-20.0, 22.0),
    (-22.0, 22.0),
    (-12.0, 24.0),
    (-12.0, 25.0),
    (-11.0, 16.0),
)


def shape(x, h, r, position, spacing, point, width, floor, follow):
    # Three factors: sensing point, second sensing area and pluck distribution.
    first = np.sin(np.pi * h * np.minimum(0.965, position * r))
    pair = np.cos(np.pi * 0.5 * spacing * x)
    contact = h * r**follow
    pick = np.sin(np.pi * h * np.minimum(0.92, point * r**follow))
    blur = np.exp(-2.0 * np.square(np.pi * width * contact))
    p = (first**2 + floor**2) * (pair**2 + 0.03141**2) * (blur * pick**2 + 0.5 * (1.0 - blur))
    return np.sqrt(np.maximum(p, 1.0e-14)), first * pair * pick


def gains(params, h, r, f, wide):
    position, spacing, point, width, floor, follow, tilt, roll, air, speed, damping, early = params
    x = h * r
    if wide:
        sense = (0.177616, 0.063685, 0.130382, 0.039682, 0.32, 0.697909)
    else:
        sense = (0.155595, 0.0, 0.151568, 0.01669, 0.32, 0.91658)
    base, sg = shape(x, h, r, *sense)
    amp, phase = shape(x, h, r, position, spacing, point, width, floor, follow)
    hz = f * h
    colour = tilt * np.log2(h) + roll * np.log10(1.0 + (x / 5.0) ** 4) + air * np.log10(1.0 + (hz / 1850.0) ** 4)
    # Avoid projecting a low-order fit through the noise floor of the
    # pickup. Limit boost near a notch of the original voicing. Keep
    # the supply of energy to upper partials bounded at the instant of release.
    taper = 1.0 / np.sqrt(1.0 + (x / 10.0) ** 6 + (hz / 2400.0) ** 8)
    db = 20.0 * np.log10(amp / base) + colour
    loss = speed * (x / 6.0) ** 1.25 + damping * (hz / 1200.0) ** 1.15
    click = early * np.log2(1.0 + hz / 1500.0)
    return (
        taper * np.clip(db, -24.0, 16.0),
        np.copysign(1.0, sg * phase),
        taper * np.clip(loss, -12.0, 32.0),
        taper * np.clip(click, -5.0, 5.0),
    )
