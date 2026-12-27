"""Scalar modal response controls for a picked magnetic string."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, kw_only=True)
class CoilResponse:
    """Adjust the two vibration planes and stroke dependence of the string.

    Lifetime is a factor. Register and fret slopes are log2 lifetime
    changes per octave of pitch and per octave of string shortening.
    Touch is the change per velocity unit about velocity .75.
    Treble acts on modal frequencies relative to a 1.2 kHz corner.
    Secondary is the second plane's lifetime relative to the first.
    Colour and touch_colour change the release spectrum in dB per octave
    of harmonic order, measured relative to the fundamental.
    """
    lifetime: float = 1.
    register: float = 0.
    fret: float = 0.
    touch: float = 0.
    treble: float = 0.
    secondary: float = 1.
    colour: float = 0.
    touch_colour: float = 0.

    def __post_init__(self):
        for name, lo, hi in (('lifetime', .4, 3.), ('register', -1., 1.), ('fret', -1., 1.),
                             ('touch', -2., 2.), ('treble', -1., 1.), ('secondary', .5, 4.),
                             ('colour', -6., 6.), ('touch_colour', -12., 12.)):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not lo <= value <= hi):
                raise ValueError(f'{name} must be finite in [{lo}, {hi}]')
            object.__setattr__(self, name, float(value))

    def factors(self, hz, ratio, velocity, h, frequency):
        """Return relative gains (dB) and primary and secondary T60 multipliers."""
        touch = velocity-.75
        shift = (self.register*np.log2(hz/220.)+self.fret*np.log2(ratio)+self.touch*touch
                 +.5*self.treble*np.log2(1.+(frequency/1200.)**2))
        life = np.clip(self.lifetime*np.exp2(shift), .25, 4.)
        gain = (self.colour+self.touch_colour*touch)*np.log2(h)
        return gain, life, np.minimum(6., life*self.secondary)
