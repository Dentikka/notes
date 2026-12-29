"""Parametric lateral guitar vibrato, independent of the source recording."""
from dataclasses import dataclass
from math import isfinite
from random import Random


@dataclass(frozen=True)
class FingerStyle:
    """One playing style, in seconds, fractions of a cycle and semitones."""

    delay: float
    period: float
    duty: float
    crest: float
    depth: float
    first_depth: float

    def __post_init__(self):
        for name, lo, hi in (("delay", 0., 2.), ("period", .1, 2.), ("duty", .2, 1.),
                             ("crest", .1, .9), ("depth", .01, 2.), ("first_depth", .01, 2.)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{name} must be in [{lo}, {hi}]")

    def pulses(self, duration, *, seed=0, strength=1.):
        """Keep the attack clear and shorten the final push before release."""
        if (type(duration) not in (int, float) or not 0 < duration <= 20
                or type(strength) not in (int, float) or not 0 <= strength <= 2):
            raise ValueError("invalid duration or strength")
        if not strength:
            return ()
        rng = Random(seed)
        start = self.delay
        rows = []
        while start < duration:
            period = self.period*rng.uniform(.96, 1.04)
            width = min(period*self.duty, duration-start)
            if width < .6*self.duty*self.period:
                break
            peak = start+width*self.crest
            depth = self.depth*rng.uniform(.85, 1.15) if rows else self.first_depth
            depth *= min(1., width/(self.duty*self.period))*strength
            rows.append((start, peak, start+width, min(3., depth)))
            start += period
        return tuple(rows)
