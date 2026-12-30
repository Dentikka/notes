"""Parametric lateral guitar vibrato, independent of the source recording."""
from dataclasses import asdict, dataclass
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
        return self._pulses(duration, seed, strength, None)

    def _pulses(self, duration, seed, strength, opening):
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
            if opening is not None and len(rows) == 1:
                # Set the second crest from the first, without changing
                # the speed of the initial rise or cutting the release.
                start = max(rows[0][2], rows[0][1]+opening-period*self.duty*self.crest)
            width = min(period*self.duty, duration-start)
            if width < .6*self.duty*self.period:
                break
            peak = start+width*self.crest
            depth = self.depth*rng.uniform(.85, 1.15) if rows else self.first_depth
            depth *= min(1., width/(self.duty*self.period))*strength
            rows.append((start, peak, start+width, min(3., depth)))
            start += period
        return tuple(rows)


@dataclass(frozen=True)
class FingerHand:
    """String-specific gestures with a separate first crest-to-crest interval.

    Each entry holds a string number (high E first), its regular style
    and the opening interval in seconds. Other strings use the pooled style.
    """

    fallback: FingerStyle
    strings: tuple[tuple[int, FingerStyle, float], ...]

    def __post_init__(self):
        if not isinstance(self.fallback, FingerStyle) or not isinstance(self.strings, (tuple, list)):
            raise ValueError("expected a fallback and string styles")
        seen = set()
        for row in self.strings:
            if not isinstance(row, (tuple, list)) or len(row) != 3:
                raise ValueError("expected string, style, first period")
            wire, style, period = row
            if (type(wire) is not int or not 1 <= wire <= 6 or wire in seen
                    or not isinstance(style, FingerStyle) or type(period) not in (int, float)
                    or not .1 <= period <= 2. or period < style.period*style.duty):
                raise ValueError("invalid or duplicate string vibrato")
            seen.add(wire)
        object.__setattr__(self, "strings", tuple(map(tuple, self.strings)))

    def pulses(self, duration, *, wire, seed=0, strength=1.):
        """Insert extra relaxation after the first push without stretching its attack."""
        if type(wire) is not int or not 1 <= wire <= 6:
            raise ValueError("expected string 1..6")
        for string, style, period in self.strings:
            if wire != string:
                continue
            return style._pulses(duration, seed, strength, period)
        return self.fallback.pulses(duration, seed=seed, strength=strength)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        """Restore a numeric profile after a JSON round trip."""
        try:
            fallback = FingerStyle(**data["fallback"])
            strings = tuple((w, FingerStyle(**s), p) for w, s, p in data["strings"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid finger hand profile") from exc
        return cls(fallback, strings)
