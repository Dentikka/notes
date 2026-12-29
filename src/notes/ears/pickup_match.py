"""Compare direct electric pickup models on the same isolated plucks."""
from dataclasses import dataclass

import numpy as np

from notes.ears.pick_envelopes import _levels
from notes.ears.timbre import _aligned
from notes.ears.timbre_diagnostics import timbre_signature
from notes.engine import RenderContext, SingleCoilGuitar, Voice
from notes.engine.coil import OPEN


@dataclass(frozen=True)
class PickupMatch:
    name: str
    harmonic_db: float
    spectrum_db: float
    positions: int

    @property
    def error_db(self):
        return (self.harmonic_db+self.spectrum_db)/2


def rank_pickups(notes, sr, candidates, *, seed=128):
    """Rank unamplified dual_pick candidates by mean relative level error.

    Each item is (string, fret, velocity, mono DI). Allow at most 0.2 s of
    silence and retain at least 0.5 s after attack. Give each position one
    vote. Scores compare models and do not identify physical wiring.
    """
    if type(sr) is not int or not 24000 <= sr <= 96000:
        raise ValueError("expected 24000 to 96000 Hz")
    if len(candidates) < 2:
        raise ValueError("need at least two candidates")
    for model in candidates.values():
        if not isinstance(model, SingleCoilGuitar) or model.pick_model != "dual" or model.amplified:
            raise ValueError("use unamplified dual_pick candidates")
    ctx = RenderContext(sr, 90.)
    groups = {}
    for wire, fret, velocity, audio in notes:
        if type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int or not 0 <= fret <= 24:
            raise ValueError("expected string 1..6 and fret 0..24")
        if isinstance(velocity, bool) or not 0 < velocity <= 1:
            raise ValueError("invalid pick velocity")
        x = np.asarray(audio, dtype=float)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("expected finite mono DI")
        key = OPEN[wire-1]+fret
        hz = 440.*2**((key-69)/12.)
        voice = Voice(hz, key, .85, velocity, dict(string=wire))
        target = _describe(x, sr, hz)
        errors = []
        for model in candidates.values():
            rng = np.random.default_rng(seed+31*wire+fret)
            y = model.voice(voice, ctx, rng)[None, :]
            for fx in model.inserts():
                y = fx.process(y, ctx)
            trial = _describe(y[0], sr, hz)
            errors.append([np.mean(abs(a-b)) for a, b in zip(target, trial, strict=True)])
        groups.setdefault((wire, fret), []).append(errors)
    if len(groups) < 3:
        raise ValueError("need three distinct string/fret positions")
    means = np.mean([np.mean(takes, axis=0) for takes in groups.values()], axis=0)
    scores = [PickupMatch(name, float(h), float(s), len(groups))
              for name, (h, s) in zip(candidates, means, strict=True)]
    return tuple(sorted(scores, key=lambda x: (x.error_db, x.name)))


def _describe(x, sr, hz):
    aligned = _aligned(x[None, :], sr, .5, reference=True)[0]
    return _levels(aligned, sr, hz), np.array(list(timbre_signature(x, sr).values()))
