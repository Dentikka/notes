"""Spectral redistribution through a nonlinear device on one aligned pluck."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DriveResponse:
    """Relative partial levels for each analysis window, including H1."""

    fundamental_hz: np.ndarray
    input_db: np.ndarray
    output_db: np.ndarray
    input_edge_db: np.ndarray
    output_edge_db: np.ndarray
    gain_db: np.ndarray

    @property
    def redistribution_db(self):
        return self.output_db - self.input_db

    @property
    def edge_change_db(self):
        return self.output_edge_db - self.input_edge_db


def _db(v):
    return 10.0 * np.log10(np.maximum(1.0e-12, v))


def drive_response(dry, wet, sr, frequency, *, starts=(0.04, 0.17, 0.30), window=0.10, harmonics=6):
    """Compare two aligned mono signals in dB relative to each window's power.

    The caller supplies the approximate fundamental of an isolated note.
    Search +/-45 cents on the input only. Integrate near the first H
    multiples of that estimate on both signals, with non-overlapping
    bands. The edge band spans 2.5 to 6 kHz. A rising relative harmonic
    can reflect either a stronger partial or a weaker fundamental.
    This measures spectral changes, without assigning them to a circuit
    component. Silence and unsupported pitch ranges are errors.
    """
    if type(sr) is not int or not 16000 <= sr <= 192000:
        raise ValueError("drive_response needs an integer sample rate in 16000..192000 Hz")
    if type(harmonics) is not int or not 2 <= harmonics <= 32:
        raise ValueError("harmonics must be an integer in 2..32")
    if not isinstance(frequency, (int, float, np.integer, np.floating)) or not 50 <= frequency <= min(
        2400.0, 0.46 * sr / harmonics
    ):
        raise ValueError("frequency and harmonics must fit below Nyquist")
    if (
        not isinstance(window, (float, int))
        or isinstance(window, bool)
        or not 0.06 <= window <= 1.0
        or window * frequency < 6
    ):
        raise ValueError("window must be in .06..1 s and cover at least six periods")
    a = np.asarray(dry, dtype=float)
    b = np.asarray(wet, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or not len(a) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("expected aligned finite mono audio")
    ts = np.asarray(starts, dtype=float)
    n = round(window * sr)
    if (
        ts.ndim != 1
        or not 1 <= len(ts) <= 128
        or not np.isfinite(ts).all()
        or ts[0] < 0
        or np.any(np.diff(ts) <= 0)
        or ts[-1] > len(a) / sr
        or round(ts[-1] * sr) + n > len(a)
    ):
        raise ValueError("starts need increasing nonnegative times inside the audio")
    size = 1 << (2 * n - 1).bit_length()
    # Bound memory even for a long series of 192 kHz windows.
    block = max(1, 2**20 // size)
    if len(ts) > block:
        chunks = [
            _windows(a, b, sr, frequency, ts[j : j + block], window, harmonics, n, size)
            for j in range(0, len(ts), block)
        ]
        return DriveResponse(
            *(np.concatenate([getattr(c, field) for c in chunks]) for field in DriveResponse.__dataclass_fields__)
        )
    return _windows(a, b, sr, frequency, ts, window, harmonics, n, size)


def _windows(a, b, sr, frequency, ts, window, harmonics, n, size):
    indices = np.rint(ts * sr).astype(int)[:, None] + np.arange(n)
    f = np.fft.rfftfreq(size, 1.0 / sr)

    def spectrum(x):
        frames = x[indices]
        frames = frames - frames.mean(1, keepdims=True)
        power = abs(np.fft.rfft(frames * np.hanning(n), size)) ** 2
        total = power.sum(1)
        if np.any(total <= 1.0e-16) or not np.isfinite(total).all():
            raise ValueError("silent or invalid analysis window")
        return power / total[:, None], total

    x, px = spectrum(a)
    y, py = spectrum(b)
    trial = frequency * np.exp2(np.arange(-45.0, 46.0) / 1200)
    idx = trial[:, None] * np.arange(1, min(5, harmonics) + 1) / f[1]
    lo = idx.astype(int)
    # Interpolate power so sub-bin shifts do not become pitch steps.
    score = np.sum((x[:, lo] * (1.0 - (idx - lo)) + x[:, lo + 1] * (idx - lo)) ** 0.45, axis=2)
    f0 = trial[np.argmax(score, axis=1)]
    center = f0[:, None] * np.arange(1, harmonics + 1)
    width = np.minimum(0.33 * f0[:, None], np.maximum(2.15 / window, 0.021 * center))
    left = np.searchsorted(f, center - width)
    right = np.searchsorted(f, center + width)

    def bands(power):
        cdf = np.column_stack([np.zeros(len(ts)), np.cumsum(power, axis=1)])
        k = np.arange(len(ts))[:, None]
        h = _db(cdf[k, right] - cdf[k, left])
        edge = _db(power[:, (f >= 2500.0) & (f < 6000.0)].sum(1))
        return h, edge

    xh, xe = bands(x)
    yh, ye = bands(y)
    return DriveResponse(f0, xh, yh, xe, ye, 10.0 * (np.log10(py) - np.log10(px)))
