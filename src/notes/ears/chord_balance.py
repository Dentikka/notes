"""Relative string-level estimates from one dry chord, before distortion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls


@dataclass(frozen=True)
class ChordBalance:
    """Relative gains for the supplied voices, in the same order as the pitches.

    clipped marks voices whose raw fit exceeds the permitted correction.
    residual is the relative L2 error in the fitted bands before clipping.
    Both are diagnostics, not a measure of perceptual quality.
    """
    gain_db: tuple[float, ...]
    clipped: tuple[bool, ...]
    residual: float


def chord_balance(reference, voices, sr, frequencies, *, window=(.16, .46), limit_db=9.) -> ChordBalance:
    """Match relative fundamental powers of sustained, separately picked strings.

    reference is a single mono DI signal. voices is (strings, samples)
    of separate, time-aligned synthesized DI signals. frequencies gives
    one nominal Hz value per voice. Measure only the requested window.
    The returned offsets can be added to per-note source_gain_db. They
    do not encode phase, absolute loudness, noise or a tuning change.

    Require distinct pitches with separable fundamentals. Some shapes
    such as octaves give cross-talk from partials. The nonnegative fit
    accounts for power from other strings in each band, assuming the
    phases are independent. This is not a source separator.
    """
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or not 8000 <= sr <= 384000:
        raise ValueError('sr must be an integer in [8000, 384000]')
    if (isinstance(limit_db, bool) or not isinstance(limit_db, (int, float, np.integer, np.floating))
            or not 0 <= limit_db <= 24):
        raise ValueError('limit_db must be in [0, 24]')
    ref = np.asarray(reference, float)
    parts = np.asarray(voices, float)
    freq = np.asarray(frequencies, float)
    if (ref.ndim != 1 or parts.ndim != 2 or parts.shape[1] != len(ref) or freq.shape != (len(parts),)
            or not 2 <= len(parts) <= 6 or not np.isfinite(ref).all() or not np.isfinite(parts).all()):
        raise ValueError('expected mono reference and 2 to 6 aligned voices with one pitch each')
    if not np.isfinite(freq).all() or np.any(freq < 40.) or np.any(freq > .4*sr):
        raise ValueError('frequencies must be finite and between 40 Hz and 0.4 times the sample rate')
    interval = np.asarray(window, float)
    if (interval.shape != (2,) or not np.isfinite(interval).all()
            or interval[0] < 0. or interval[1]-interval[0] < .18 or interval[1] > len(ref)/sr):
        raise ValueError('window must span at least 180 ms within both signals')
    start, stop = np.rint(interval*sr).astype(int)
    width = np.maximum(1.5*sr/(stop-start), freq*.027)
    distances = abs(freq[:, None]-freq)
    np.fill_diagonal(distances, np.inf)
    if np.any(distances < sr/(stop-start)):
        raise ValueError('unresolved or unison pitches')
    width = np.minimum(width, .48*distances.min(1))
    n = 1 << int(4*(stop-start)-1).bit_length()
    f = np.fft.rfftfreq(n, 1./sr)
    windowed = np.vstack([ref[start:stop], parts[:, start:stop]])*np.hanning(stop-start)
    power = abs(np.fft.rfft(windowed, n, axis=1))**2
    bands = np.array([power[:, abs(f-hz) <= span].sum(1) for hz, span in zip(freq, width, strict=True)])
    matrix, target = bands[:, 1:], bands[:, 0]
    if (not target.any() or not matrix.any() or np.linalg.cond(matrix) > 1.e5
            or np.any(np.diag(matrix) < 1.e-6*matrix.max())):
        raise ValueError('silent or ambiguous chord fundamentals')
    gains, error = nnls(matrix/matrix.max(), target/target.max())
    if not gains.any():
        raise ValueError('no supported string levels')
    # Remove the common power scale before bounding the offsets.
    offsets = 10.*np.log10(np.maximum(1.e-12, gains/gains.mean()))
    return ChordBalance(tuple(float(v) for v in np.clip(offsets, -limit_db, limit_db)),
                        tuple(bool(v) for v in abs(offsets) > limit_db),
                        float(error/np.linalg.norm(target/target.max())))
