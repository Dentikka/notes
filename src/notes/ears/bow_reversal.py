"""Infer a two-note bow reversal from its dynamic contour."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from notes.engine.bow_turn import speed_fraction


@dataclass(frozen=True)
class BowReversal:
    """Acoustic estimate in seconds. center_s does not move the score."""

    center_s: float
    brake: float
    recovery: float
    residual_db: float
    pause: float
    depth_db: float
    error_db: float

    def params(self):
        """Four bounded numeric parameters accepted by Music.rebow()."""
        return dict(brake=self.brake, recovery=self.recovery, residual_db=self.residual_db, pause=self.pause)


def _envelope(t, center, brake, recovery, level, pause):
    """Smoothed power of a carrier and its quadrature residual."""
    distance = t - center
    left = distance < -0.5 * pause
    before = (-distance - 0.5 * pause) / brake
    after = (distance - 0.5 * pause) / recovery
    speed = np.where(left, speed_fraction(before, True), speed_fraction(after, False))
    memory = np.exp(-np.clip(distance + 0.5 * pause, 0.0, pause) / 0.075)
    residual = 10.0 ** (level / 20.0) * (1.0 - speed**2) * memory
    p = speed**2 + residual**2
    return 10.0 * np.log10(
        np.maximum(np.convolve(np.pad(p, (10, 9), mode="edge"), np.ones(20) / 20.0, mode="valid"), 1.0e-6)
    )


def bow_reversal(audio, sr, *, start, end):
    """Fit a single labelled reversal with at least 200 ms of steady audio on each side.

    Returns None if both flanks do not support a clear dip. The result
    describes the recorded dynamics, including overlapping resonances,
    microphone and room. It is not a measurement of the bow's position.
    """
    if isinstance(sr, (bool, np.bool_)) or not isinstance(sr, (int, np.integer)) or not 8000 <= sr <= 384000:
        raise ValueError("invalid integer sample rate")
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("expected finite mono audio")
    if (
        any(
            isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, float, np.integer, np.floating))
            for t in (start, end)
        )
        or not 0.20 <= start < end <= len(x) / sr - 0.20
        or end - start < 0.01
        or end - start > 3.0
    ):
        raise ValueError("expected a 10 ms to 3 s bracket with 200 ms of context on both sides")
    peak = np.max(abs(x))
    if not peak:
        raise ValueError("silent audio")
    edges = np.rint(np.arange(int(len(x) * 1000 / sr) + 1) * sr / 1000).astype(int)
    energy = np.diff(np.r_[0.0, np.cumsum(np.square(x / peak))][edges]) / np.diff(edges)
    level = 10 * np.log10(np.maximum(1.0e-14, np.convolve(energy, np.ones(20) / 20.0, mode="same")))
    a, b = round(start * 1000), round(end * 1000)
    pre = np.median(level[a - 180 : a - 30])
    post = np.median(level[b + 30 : b + 180])
    if min(pre, post) < -90:
        raise ValueError("silent context around transition")
    i = int(np.argmin(level[a:b])) + a
    depth = (pre + post) * 0.5 - level[i]
    if min(pre, post) - level[i] < 2.5:
        return None
    left = right = i
    while left > a - 70 and level[left] < pre - 3.0:
        left -= 1
    while right < b + 70 and level[right] < post - 3.0:
        right += 1
    if right - left < 8:
        return None
    start_s = max((a - 145) / 1000, (left - 180) / 1000)
    end_s = min((b + 145) / 1000, (right + 180) / 1000)
    grid = np.arange(round(start_s * 1000), round(end_s * 1000))
    times = grid * 0.001
    base = (pre + post) * 0.5

    def objective(p):
        center, brake, recovery, db, pause = p
        envelope = _envelope(times, *p)
        change = 0.5 * (post - pre) * np.tanh((times - center) / 0.016)
        residual = np.maximum(level[grid] - base, -55.0) - np.maximum(envelope + change, -55.0)
        # Keep the overall depth informative even for very short changes.
        bottom = depth + np.min(envelope + change)
        return np.r_[residual[::2], bottom * 2.0, (brake - recovery) * 6.0, pause * 4.0]

    center = i * 0.001
    lo = [start, 0.005, 0.005, -40.0, 0.0]
    hi = [end, 0.6, 0.6, 0.0, 1.0]

    def fit(rest):
        init = [
            center - rest / 2,
            max(0.02, 1.52 * ((i - left) * 0.001 - rest)),
            max(0.02, 1.23 * (right - i) * 0.001),
            -depth + rest * 92.0,
            rest,
        ]
        return least_squares(
            objective,
            np.clip(init, lo, hi),
            bounds=(lo, hi),
            x_scale=[0.06, 0.1, 0.1, 10.0, 0.15],
            max_nfev=70,
            loss="soft_l1",
            f_scale=2.0,
        )

    proposals = [fit(0.0)]
    if depth > 16.0:
        proposals.append(fit(min(1.0, 0.0086 * max(0.0, depth - 12.0))))
    best = min(proposals, key=lambda r: r.cost)
    return BowReversal(*map(float, best.x), float(depth), float(np.mean(abs(best.fun[:-3]))))
