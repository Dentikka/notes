"""Measure contact duration and relative level from an isolated pluck."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from notes.engine.pick_contact import MAX_LEAD


@dataclass(frozen=True)
class PickGesture:
    """A timing and level estimate, with no sampled signal.

    release_s is an acoustic landmark in seconds from the start of the
    recording. It is not a measurement of physical hand motion. truncated
    flags possible missing lead-in or a longer gesture than we can model.
    """
    release_s: float
    lead_s: float
    level_db: float | None
    truncated: bool

    def params(self) -> dict[str, float]:
        """Bounded note parameters for SteelGuitar(attack='prepared')."""
        result = {'pick_lead': self.lead_s}
        if self.level_db is not None:
            result['pick_level_db'] = float(np.clip(self.level_db, -60., -10.))
        return result


def pick_gesture(audio: np.ndarray, sr: int) -> PickGesture:
    """Estimate a single clean pluck from mono or channels-first audio.

    Measure the time from the 2% to the 35% crossing of the peak 1 ms
    RMS in the first half second. Allow for 2 ms of string rise. A
    separate precursor is only resolved when at least 4 ms remain.
    Use relative RMS, never the source signal or the source's volume.
    Background noise or a previous note can mask the quiet contact.
    """
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or not 8000 <= sr <= 384000:
        raise ValueError('pick_gesture requires an integer sample rate in 8000..384000 Hz')
    x = np.asarray(audio, dtype=float)
    if (x.ndim not in (1, 2) or not x.size or x.shape[-1] < .12*sr or not np.isfinite(x).all()
            or (x.ndim == 2 and x.shape[0] > 8)):
        raise ValueError('expected finite mono or channels-first audio of at least 120 ms')
    x = np.atleast_2d(x)[:, :round(.6*sr)]
    if np.max(x.std(axis=1)) < 1e-9:
        raise ValueError('silent or constant pluck')
    power = (x*x).mean(axis=0)
    frame = round(.001*sr)
    frames = min(round(.5*sr), len(power))//frame
    env = np.sqrt(power[:frames*frame].reshape(frames, frame).mean(axis=1))
    peak = env.max()
    if not peak:
        raise ValueError('no pluck in first half second')
    strong = int(np.argmax(env >= .35*peak))
    weak = int(np.argmax(env >= .02*peak))
    # With a short pickup at the start, the release may be frame zero.
    start = max(0, strong*frame-round(.002*sr))
    end = start+round(.1*sr)
    if end > len(power):
        raise ValueError('need 100 ms after the pluck')
    count = start-weak*frame
    truncated = bool(weak == 0 or count > round(MAX_LEAD*sr))
    if count < .004*sr:
        return PickGesture(start/sr, 0., None, truncated)
    count = min(count, round(MAX_LEAD*sr))
    # In a short stroke a single frame of the much stronger release
    # can dominate a mean. Estimate the typical level of the loading
    # interval from its 1 ms blocks, leaving the last millisecond out.
    blocks = (count-frame)//frame
    before = np.median(power[start-count:start-count+blocks*frame].reshape(-1, frame).mean(axis=1))
    if not before:
        before = power[start-count:start].mean()
    after = power[start:end].mean()
    if not after or not before:
        raise ValueError('insufficient energy around release')
    return PickGesture(start/sr, min(MAX_LEAD, count/sr), float(10*np.log10(before/after)), truncated)
