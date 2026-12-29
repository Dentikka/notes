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

    @classmethod
    def restore_dynamics(cls, dry, wet, ctx: RenderContext, *, amount=.6, target_lufs=None):
        """Recover accents after compression using aligned renders of the same part.

        Compare 100 ms RMS windows on a 50 ms grid. A single stereo ride
        preserves pan. Limit contrasts to +/-6 dB and ignore silent flanks.
        Append the returned fader after the wet chain, at the same score offset.
        """
        from notes.engine.loudness import lufs

        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0 <= amount <= 1:
            raise ValueError("amount must be in [0,1]")
        a, b = (np.atleast_2d(np.asarray(x, dtype=float)) for x in (dry, wet))
        if a.shape != b.shape or a.ndim != 2 or a.shape[0] not in (1, 2) or not a.size:
            raise ValueError("expected aligned mono or stereo renders")
        hop = max(1, ctx.samples(.05))
        centres = np.arange(0, a.shape[1], hop)
        lo = np.maximum(centres-hop, 0)
        hi = np.minimum(centres+hop, a.shape[1])

        def levels(x):
            if not np.isfinite(x).all() or np.max(abs(x)) < 1.e-9:
                raise ValueError("expected finite non-silent audio")
            energy = np.r_[0., np.cumsum(np.mean(x*x, axis=0))]
            return 10*np.log10(np.maximum((energy[hi]-energy[lo])/(hi-lo), 1.e-18))

        before, after = levels(a), levels(b)
        valid = (before > before.max()-35.) & (after > after.max()-35.)
        if not valid.any():
            raise ValueError("no overlapping active windows")
        delta = before-after
        db = np.where(valid, np.clip(amount*(delta-np.median(delta[valid])), -6., 6.), 0.)
        db = np.convolve(np.pad(db, 1, mode="edge"), [.2, .6, .2], mode="valid")
        tempo = TempoMap(ctx.tempo or ((0, ctx.bpm),))
        beats = [Fraction(tempo.beat((ctx.offset+int(i))/ctx.sr)).limit_denominator(1000000) for i in centres]
        ride = cls(points=list(zip(beats, db, strict=True)))
        target = lufs(b, ctx.sr) if target_lufs is None else target_lufs
        trim = target - lufs(ride.process(b, ctx), ctx.sr)
        return cls(points=list(zip(beats, db+trim, strict=True)))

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
