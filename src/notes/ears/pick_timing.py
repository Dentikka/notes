"""Timing estimates for isolated palm-muted notes and clean electric scale exercises."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

from notes.engine.coil import OPEN


@dataclass(frozen=True)
class PickTime:
    """One local attack candidate in seconds. None means insufficient evidence."""

    onset: float | None
    contrast_db: float


@dataclass(frozen=True)
class PalmStop:
    """A suggested duration for nickel palm_span. None for uncertain or censored tails."""

    span: float | None
    decay_time: float | None
    tonal_fraction: float
    censored: bool


def _audio(audio, sr):
    if isinstance(sr, (bool, np.bool_)) or not isinstance(sr, (int, np.integer)) or not 8000 <= sr <= 192000:
        raise ValueError("expected an integer sample rate in 8000..192000 Hz")
    x = np.asarray(audio, dtype=float)
    if x.ndim not in (1, 2) or not x.size or x.shape[-1] < sr * 0.12 or not np.isfinite(x).all():
        raise ValueError("expected at least 120 ms of finite audio")
    if x.ndim == 2:
        if len(x) > 8:
            raise ValueError("expected channels first")
        x = x[np.argmax(np.var(x, axis=1))]
    peak = np.max(np.abs(x))
    return x / peak if peak > 0 else x


def pick_onsets(audio, sr, stamps):
    """Refine approximate note-on times of a magnetic pickup, without reordering.

    Compare the rises in treble and full-band energy to the preceding few
    milliseconds. Search from 112 ms before to 56 ms after each timestamp.
    These are independent candidates, so doubled or overlapping MIDI events
    can refer to the same physical attack.
    """
    x = _audio(audio, sr)
    frame = round(sr * 0.001)
    rate = sr / frame

    def step(hz, window):
        z = sosfilt(butter(3, hz, btype="high", fs=sr, output="sos"), x)
        energy = (z[: len(z) // frame * frame].reshape(-1, frame) ** 2).mean(1)
        level = 10 * np.log10(np.maximum(1e-12, uniform_filter1d(energy, window)))
        return np.roll(level, -3) - uniform_filter1d(np.roll(level, 6), 8)

    novelty = 0.4 * step(65.0, 6) + 0.6 * step(1550.0, 3)
    results = []
    for stamp in stamps:
        if (
            isinstance(stamp, (bool, np.bool_))
            or not isinstance(stamp, (float, int, np.floating, np.integer))
            or not 0 <= stamp <= len(x) / sr
        ):
            raise ValueError("expected onset times within the recording")
        center = round(stamp * rate)
        ix = np.arange(max(12, center - round(0.112 * rate)), min(len(novelty) - 8, center + round(0.056 * rate)))
        j = ix[np.argmax(novelty[ix] - 0.055 * np.abs((ix - center) * 1000 / rate + 26))]
        confidence = float(novelty[j])
        results.append(PickTime(j / rate if confidence >= 5 else None, confidence))
    return tuple(results)


def palm_stop(audio, sr, *, pitch, string):
    """Measure one pluck starting at the attack, ending before the next pick.

    Requires a known pitch and an isolated DI signal. Project the first four
    partials with a short tapered least-squares fit, rejecting slow offsets.
    Require evidence of an actual fall, not a crop at the end of the buffer.
    Convert the measured 16 dB crossing into a gate for the nickel model.
    The conversion is based on synthetic strokes at default pressure.
    """
    if type(string) is not int or not 1 <= string <= 6:
        raise ValueError("string must be 1..6")
    i = string - 1
    if (
        isinstance(pitch, (bool, np.bool_))
        or not isinstance(pitch, (float, int, np.floating, np.integer))
        or not OPEN[i] <= pitch <= OPEN[i] + 24
    ):
        raise ValueError("pitch must be playable on this string within 24 frets")
    x = _audio(audio, sr)[:sr]
    hz = 440 * np.exp2((pitch - 69) / 12)
    n = round(np.clip(3.75 / hz, 0.016, 0.05) * sr)
    t = np.arange(n) / sr
    f = 2 * np.pi * t[:, None] * hz * np.arange(1, min(4, int(0.46 * sr / hz)) + 1)
    basis = np.c_[np.ones(n), np.linspace(-1.0, 1.0, n), np.sin(f), np.cos(f)]
    w = np.hanning(n)
    fit = np.linalg.pinv(basis.T @ (w[:, None] * basis)) @ basis.T * w
    hop = round(0.003 * sr)
    windows = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    coeff = windows @ fit.T
    power = 0.5 * np.sum(coeff[:, 2:] ** 2, axis=1)
    peak = int(np.argmax(power[: round(0.065 * sr / hop)]))
    residual = windows[peak] - coeff[peak] @ basis.T
    full = windows[peak] - coeff[peak, :2] @ basis[:, :2].T
    frac = float(np.clip(1.0 - (w @ residual**2) / max(w @ full**2, 1.0e-12), 0.0, 1.0))
    # A nearby upper partial alone can project onto this short basis.
    # Require both a majority of explained energy and a supported root.
    root = 0.5 * (coeff[peak, 2] ** 2 + coeff[peak, 2 + f.shape[1]] ** 2)
    if frac < 0.5 or root < 0.003 * power[peak] or power[peak] < 1.0e-10:
        return PalmStop(None, None, frac, False)
    hits = np.flatnonzero(np.convolve((power[peak:] < power[peak] * 0.02512).astype(float), np.ones(5), "valid") == 5)
    if not len(hits):
        return PalmStop(None, None, frac, True)
    at = float(((peak + hits[0]) * hop + 0.5 * n) / sr)
    # Approximate inverse of the model's early decay. The low E has a
    # significantly slower closing ramp and a stronger fret dependence.
    slope = (0.87, 0.9, 0.91, 0.78, 0.85, 0.61)[i]
    offset = (0.006, 0.007, 0.008, 0.009, 0.011, 0.018)[i]
    if i == 5:
        slope -= 0.075 * max(0.0, (pitch - OPEN[i] - 10.0) / 12.0)
        offset -= 0.00055 * (pitch - OPEN[i])
    return PalmStop(float(np.clip((at - offset) / slope, 0.028, 0.8)), at, frac, False)
