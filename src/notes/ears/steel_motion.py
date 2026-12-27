"""Pitch and partial trajectories of one known acoustic-guitar pluck."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from notes.engine.steel_motion import pitch_offset

# Window centres in seconds from the first substantial stroke.
CENTRES = (0.035, 0.059, 0.095, 0.15, 0.23, 0.33, 0.49, 0.72, 1.04, 1.45)


def _weighted_median(x, weights):
    order = np.argsort(x)
    w = weights[order]
    return float(x[order[np.searchsorted(np.cumsum(w), 0.5 * w.sum())]])


def _radius(t, sr):
    return round(min(1.86 * t, 0.065 + 0.12 * t, 0.176) * sr / 2.0)


def track(x, sr, f0):
    """Measure near-harmonic modal lines with variable-width Hann windows."""
    nfft = 1 << int(np.ceil(np.log2(sr / 3)))
    h = np.arange(1.0, 13.0)
    # Search for the tip of a local peak. The bounds stop before
    # either neighbouring mode, even on the lowest open string.
    span = min(0.38 * f0, max(24.0, f0 * 0.22))
    ix = np.rint(f0 * h * nfft / sr).astype(int)[:, None] + np.arange(
        -round(span * nfft / sr), round(span * nfft / sr) + 1
    )
    ix = ix.clip(1, nfft // 2 - 1)
    out = np.full((len(CENTRES), len(h), 3), np.nan)
    for j, t in enumerate(CENTRES):
        n = _radius(t, sr) * 2
        start = round(t * sr) - n // 2
        if start < 0 or start + n > len(x):
            continue
        s = x[start : start + n]
        win = np.hanning(n)
        db = 20.0 * np.log10(np.maximum(1.0e-10, 2.0 * abs(np.fft.rfft(win * s, nfft)) / win.sum()))
        mid = np.argmax(db[ix], axis=1)
        k = ix[np.arange(len(h)), mid]
        a, b, c = db[k - 1], db[k], db[k + 1]
        delta = np.clip(0.5 * (a - c) / np.minimum(a + c - 2 * b, -1.0e-9), -0.5, 0.5)
        level = b - 0.25 * (a - c) * delta
        freq = (k + delta) * sr / nfft
        contrast = level - np.percentile(db[ix], 15, axis=1)
        good = (
            (mid > 0)
            & (mid < ix.shape[1] - 1)
            & (freq < 0.45 * sr)
            & (abs(freq / f0 / h - 1.0) < 0.036)
            & (a + c < 2 * b)
        )
        out[j, good] = np.stack((freq, level, contrast), axis=1)[good]
    return out


def _drift(peaks):
    f, a, c = peaks.transpose(2, 0, 1)
    # Reject background with no clearly resolved line or outliers.
    strongest = np.max(np.where(np.isfinite(a), a, -200.0), axis=1, keepdims=True)
    mask = (c > 5.0) & (a > np.maximum(-92.0, strongest - 37.0)) & (f < 6500.0)
    # Difference each partial against its own stable pitch. Inharmonicity
    # cancels before combining the partial estimates.
    delta = 1200.0 * np.log2(f / f[5])
    out = []
    support = []
    for i, di in enumerate(delta):
        keep = mask[i] & mask[5] & (np.abs(di) < 55.0) & (np.arange(len(di)) < 8)
        support.append(int(np.count_nonzero(keep)))
        gain = np.minimum(a[i], a[5]) - np.minimum(strongest[i], strongest[5])
        weights = np.minimum(1.0, 10.0 ** ((gain + 9.0) / 27.0)) * np.minimum(1.0, f[i] / 290.0)
        out.append(_weighted_median(di[keep], weights[keep]) if np.any(keep) else np.nan)
    return np.array(out), tuple(support)


@dataclass(frozen=True)
class PluckMotion:
    """Relative to the 330 ms window. Missing measurements are None."""

    onset_s: float
    times_s: tuple[float, ...]
    cents: tuple[float | None, ...]
    partial_counts: tuple[int, ...]

    def _estimate(self, string, velocity, attack_only):
        if type(string) is not int or not 1 <= string <= 6:
            raise ValueError("string must be an integer in 1..6")
        if (
            isinstance(velocity, (bool, np.bool_))
            or not isinstance(velocity, (int, float, np.floating, np.integer))
            or not 0.0 <= velocity <= 1.0
        ):
            raise ValueError("velocity must be finite in [0,1]")
        t = np.asarray(self.times_s)
        if attack_only:
            background = 100.0 * pitch_offset(t, string - 1, velocity, attack_cents=0.0)
            prediction = 100.0 * pitch_offset(t, string - 1, velocity, attack_cents=1.0) - background
        else:
            background = np.zeros_like(t)
            prediction = 100.0 * pitch_offset(t, string - 1, velocity)
        origin = self.times_s.index(0.33)
        pred = prediction[:origin] - prediction[origin]
        measured = np.asarray(self.cents[:origin], dtype=float) - (background[:origin] - background[origin])
        ok = (np.asarray(self.partial_counts[:origin]) >= 2) & np.isfinite(measured) & (pred > 0.12)
        if ok.sum() < 3 or np.linalg.norm(pred[ok]) < 0.75:
            return None
        amplitude = measured[ok] / pred[ok]
        return float(np.clip(_weighted_median(amplitude, pred[ok]), 0.0, 9.0 if attack_only else 2.0))

    def tension_for(self, string: int, velocity: float) -> float | None:
        """Estimate the global tension control using the attack and a 330 ms anchor.

        For a plain isolated pluck without vibrato or bends. Requires at
        least three early windows with multiple supporting partials.
        """
        return self._estimate(string, velocity, False)

    def attack_cents_for(self, string: int, velocity: float) -> float | None:
        """Fit only the fast loss of excess tension, keeping slow relaxation intact.

        Pass as attack_cents to SteelGuitar.responsive() with tension=1.
        The conservative fit range is 0..9 cents. Missing support gives None.
        """
        return self._estimate(string, velocity, True)


def pluck_motion(audio: np.ndarray, sr: int, pitch: float, *, a4: float = 440.0) -> PluckMotion:
    """Follow up to eight partials of a single unaccompanied note.

    The attack is the first 1 ms frame above 35% of the maximum RMS
    in the first half-second. Input can be mono or channels-first stereo.
    Each partial uses its own frequency at 330 ms as a tuning reference.
    A static pitch offset and static string dispersion largely cancel.
    """
    if isinstance(sr, (bool, np.bool_)) or not isinstance(sr, (int, np.integer)) or not 8000 <= sr <= 384000:
        raise ValueError("expected integer sample rate in 8000..384000 Hz")
    for value, lo, hi, name in [(pitch, 40.0, 84.0, "pitch"), (a4, 380.0, 500.0, "a4")]:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not lo <= value <= hi
        ):
            raise ValueError(f"{name} must be finite in [{lo}, {hi}]")
    x = np.asarray(audio, dtype=float)
    if (
        x.ndim not in (1, 2)
        or (x.ndim == 2 and x.shape[0] not in (1, 2))
        or x.shape[-1] < 0.4 * sr
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected at least .4 s of finite mono or stereo audio")
    if x.ndim == 2:
        x = x.mean(axis=0)
    width = round(sr * 0.001)
    count = min(sr // 2, len(x)) // width
    levels = np.sqrt(np.mean(x[: count * width].reshape(count, width) ** 2, axis=1))
    if not levels.max():
        raise ValueError("no pluck in first half second")
    onset = int(np.argmax(levels > 0.35 * levels.max())) * width
    if len(x) - onset < 0.4 * sr:
        raise ValueError("need .4 s of audio after the attack")
    y = x[onset:] / levels.max() * 0.1
    peaks = track(y, sr, float(a4) * 2 ** ((pitch - 69.0) / 12.0))
    drift, support = _drift(peaks)
    # Noise also has local peaks. Require at least one resolved partial
    # to account for a substantial part of the window's pressure.
    anchor = CENTRES[5]
    center, radius = round(anchor * sr), _radius(anchor, sr)
    window = np.hanning(2 * radius)
    section = y[center - radius : center + radius]
    rms = np.linalg.norm(window * section) / np.linalg.norm(window)
    strongest = np.max(np.nan_to_num(10.0 ** (peaks[5, :8, 1] / 20.0)))
    if not support[5] or not rms or strongest < 0.42 * rms:
        raise ValueError("no pitch support at 330 ms")
    return PluckMotion(onset / sr, CENTRES, tuple(float(v) if np.isfinite(v) else None for v in drift), support)
