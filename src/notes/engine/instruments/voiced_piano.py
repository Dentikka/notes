"""Sparse, velocity-aware voicing of the hammer piano's existing modal readout."""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from itertools import groupby

import numpy as np

from notes.engine.base import RenderContext, Voice
from notes.engine.instruments.orchestral import Piano
from notes.engine.registry import register_instrument


@dataclass(frozen=True)
class PianoAnchor:
    """Relative level and time-varying harmonic corrections in dB at one key and touch."""

    pitch: int
    velocity: float
    gain_db: float
    partial_db: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if type(self.pitch) is not int or not 0 <= self.pitch <= 127:
            raise ValueError('anchor pitch must be an integer MIDI key')
        for value, lo, hi in [(self.velocity, 0., 1.), (self.gain_db, -24., 24.)]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
                raise ValueError('invalid piano anchor velocity or gain')
        db = np.asarray(self.partial_db)
        if (db.ndim != 2 or not 1 <= db.shape[0] <= 32 or not 1 <= db.shape[1] <= 32
                or db.dtype.kind not in 'iuf' or not np.isfinite(db).all() or db.min() < -24 or db.max() > 24):
            raise ValueError('partial_db needs a finite time by partial matrix in [-24,24] dB')
        object.__setattr__(self, 'partial_db', tuple(tuple(map(float, row)) for row in db))


def _weights(axis, value):
    i = bisect_left(axis, value)
    if i == 0 or i == len(axis) or axis[i] == value:
        return [(min(i, len(axis)-1), 1.)]
    fraction = (value-axis[i-1])/(axis[i]-axis[i-1])
    return [(i-1, 1.-fraction), (i, fraction)]


@register_instrument('voiced_piano')
@dataclass(frozen=True, kw_only=True)
class VoicedPiano(Piano):
    """Hammer piano with independent readout and register balance controls.

    Interpolate in dB across the actual velocities available on each key,
    then between adjacent keys. Outside the table, fade back to the original
    over one octave. A manual partial_gain_points setting overrides timbre
    correction. The level correction also applies to the optional impact.
    """

    model: str = 'hammer_damped'
    anchors: tuple[PianoAnchor, ...] = ()
    times: tuple[float, ...] = ()
    voicing_amount: float = 1.
    balance_amount: float = 1.

    def __post_init__(self):
        super().__post_init__()
        if self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('voicing requires a hammer piano')
        for value in (self.voicing_amount, self.balance_amount):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError('voicing and balance amounts must be in [0,1]')
        if not isinstance(self.anchors, (list, tuple)) or len(self.anchors) > 1024:
            raise ValueError('expected at most 1024 piano anchors')
        anchors = tuple(PianoAnchor(**a) if isinstance(a, Mapping) else a for a in self.anchors)
        if not all(isinstance(a, PianoAnchor) for a in anchors):
            raise ValueError('invalid piano anchor')
        times = np.asarray(self.times)
        if (times.ndim != 1 or times.dtype.kind not in 'iuf' or bool(times.size) != bool(anchors)
                or not np.isfinite(times).all() or np.any(times < 0) or np.any(np.diff(times.astype(float)) <= 0)):
            raise ValueError('expected increasing nonnegative voicing times')
        if len({(a.pitch, a.velocity) for a in anchors}) != len(anchors):
            raise ValueError('duplicate key and velocity')
        if any(len(a.partial_db) != len(times) or len(a.partial_db[0]) != len(anchors[0].partial_db[0])
               for a in anchors):
            raise ValueError('piano anchors must share one time and partial grid')
        object.__setattr__(self, 'anchors', tuple(sorted(anchors, key=lambda a: (a.pitch, a.velocity))))
        object.__setattr__(self, 'times', tuple(map(float, times)))

    def to_spec(self):
        return {**super().to_spec(), 'anchors': [asdict(a) for a in self.anchors]}

    def attack_only(self, end: float = .095) -> VoicedPiano:
        """Use only the initial readout correction, fading to unity by end.

        Disable the table's overall balance gain. Leave contact parameters,
        pedal, manual gain curves and any synthetic action component alone.
        """
        if (isinstance(end, bool) or not isinstance(end, (int, float)) or not np.isfinite(end)
                or end < .04 or (self.times and end <= self.times[0])):
            raise ValueError('end must be at least .04 seconds and later than the first knot')
        if not self.anchors:
            return self
        zero = (0.,)*len(self.anchors[0].partial_db[0])
        anchors = tuple(replace(a, partial_db=(a.partial_db[0], zero)) for a in self.anchors)
        return replace(self, times=(self.times[0], float(end)), anchors=anchors, balance_amount=0.)

    def correction(self, pitch, velocity):
        if not np.isfinite((pitch, velocity)).all() or not 0 <= velocity <= 1:
            raise ValueError('invalid voicing coordinates')
        if not self.anchors:
            return 0., ()
        keys = {k: list(group) for k, group in groupby(self.anchors, key=lambda a: a.pitch)}
        axis = list(keys)
        fade = max(0., 1.-max(axis[0]-pitch, pitch-axis[-1], 0.)/12.)
        if not fade:
            return 0., ()
        db = np.zeros_like(self.anchors[0].partial_db, dtype=float)
        gain = 0.
        for i, u in _weights(axis, pitch):
            touches = keys[axis[i]]
            for j, w in _weights([a.velocity for a in touches], velocity):
                gain += u*w*touches[j].gain_db
                db += u*w*np.asarray(touches[j].partial_db)
        points = ()
        if self.voicing_amount:
            gains = 10**(db*(fade*self.voicing_amount/20))
            points = tuple((time, *map(float, row)) for time, row in zip(self.times, gains, strict=True))
        return gain*fade*self.balance_amount, points

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        gain, points = self.correction(v.pitch, v.vel)
        if points and not self.partial_gain_points and 'partial_gain_points' not in v.params:
            v = replace(v, params={**v.params, 'partial_gain_points': points})
        wave = super().voice(v, ctx, rng)
        return wave*10**(gain/20) if gain else wave
