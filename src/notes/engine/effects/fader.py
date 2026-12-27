"""Gain rides on the absolute score clock, before or after other inserts."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from notes.engine.base import Effect, RenderContext
from notes.engine.registry import register_effect
from notes.ir.score import TempoMap


@register_effect("fader")
@dataclass(frozen=True, kw_only=True)
class Fader(Effect):
    """Piecewise-linear dB per beat with endpoint hold, common to all channels.

    Pass (absolute beat, dB) pairs in strictly increasing order. Time zero
    is the beginning of the song, even if this track or buffer starts later.
    Put the fader behind a pedal and cabinet to preserve their working level.
    """

    points: tuple[tuple[Fraction | str | float | int, float], ...] = ()

    def __post_init__(self):
        if not isinstance(self.points, (tuple, list)):
            raise ValueError("fader points must be (beat, dB) pairs")
        rows = []
        last = Fraction(-1)
        for row in self.points:
            if not isinstance(row, (tuple, list)) or len(row) != 2:
                raise ValueError("fader points must be (beat, dB) pairs")
            beat, gain = row
            if isinstance(beat, bool) or not isinstance(beat, (Fraction, int, float, str)):
                raise ValueError("invalid fader beat")
            try:
                at = Fraction(str(beat))
                if at < 0 or at <= last or float(at) <= float(last):
                    raise ValueError
            except (ValueError, ZeroDivisionError, OverflowError) as error:
                raise ValueError("fader beats must be finite, nonnegative and strictly increasing") from error
            if (
                isinstance(gain, (bool, np.bool_))
                or not isinstance(gain, (int, float, np.integer, np.floating))
                or not -120 <= gain <= 24
            ):
                raise ValueError("fader gain must be finite in [-120,24] dB")
            rows.append((str(at), float(gain)))
            last = at
        object.__setattr__(self, "points", tuple(rows))

    def process(self, x: np.ndarray, ctx: RenderContext) -> np.ndarray:
        if not self.points or not x.size or not any(g for _, g in self.points):
            return x
        points = ctx.tempo or ((Fraction(0), ctx.bpm),)
        tempo = TempoMap(points)
        beats = [float(Fraction(t)) for t, _ in self.points]
        levels = [g for _, g in self.points]
        # Insert a knot at each tempo change to preserve the slope in beats.
        grid = np.union1d(beats, [float(t) for t, _ in points])
        samples = [tempo.seconds(t) * ctx.sr for t in grid]
        values = np.interp(grid, beats, levels)
        # Interpolate on the absolute sample index so split renders agree.
        db = np.interp(ctx.offset + np.arange(x.shape[-1]), samples, values)
        return x * 10.0 ** (db / 20.0)
