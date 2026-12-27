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
    With secondary_corner > 0, apply that ratio progressively above
    the fundamental. The corner is in Hz and the fundamental is unchanged.
    Colour and touch_colour change the release spectrum in dB per octave
    of harmonic order, measured relative to the fundamental.
    """
    lifetime: float = 1.
    register: float = 0.
    fret: float = 0.
    touch: float = 0.
    treble: float = 0.
    secondary: float = 1.
    secondary_corner: float = 0.
    colour: float = 0.
    touch_colour: float = 0.

    @classmethod
    def preset(cls, name: str, **overrides) -> CoilResponse:
        """Scalar fits to isolated bridge DI notes (FSBS) or three pickups
        (EGFxSet). Use with fret_damping=1 and sustain=1. These effective
        parameters describe the recordings, not measured material properties.
        """
        if name == 'fsbs':
            options = dict(lifetime=1.4962, register=-.2007, fret=-.0746, touch=.1156, treble=-.0715,
                           secondary=2.2026, colour=-1.1427, touch_colour=8.)
        elif name == 'egfx':
            options = dict(lifetime=.9839, register=-.0024, fret=-.4246, treble=.1331,
                           secondary=2.1302, colour=-.2314)
        else:
            raise ValueError('unknown response, use fsbs or egfx')
        return cls(**{**options, **overrides})

    def __post_init__(self):
        for name, lo, hi in (('lifetime', .4, 3.), ('register', -1., 1.), ('fret', -1., 1.),
                             ('touch', -2., 2.), ('treble', -1., 1.), ('secondary', .5, 4.),
                             ('secondary_corner', 0., 16000.),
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
        ratio = self.secondary
        if self.secondary_corner:
            excess = np.maximum(0., frequency**2-hz**2)
            ratio = 1.+(ratio-1.)*excess/(excess+self.secondary_corner**2)
        return gain, life, np.minimum(6., life*ratio)
