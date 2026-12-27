"""Acoustic separation of two consecutive bowed notes."""
from __future__ import annotations

import numpy as np


def bow_pause(audio, sr, *, start, end):
    """Estimate a rest in seconds for Music.rebow(pause=...) from a dry pair.

    start and end bracket an annotated change in seconds, with at least
    200 ms of steady playing on either side. Use the longest span at least
    12 dB below both notes after averaging over 20 ms. Short dips belong
    to the reversal itself. A relative level is not a measurement of hand
    contact: a quiet note, room reflections or overlap may mask a pause.
    """
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or not 8000 <= sr <= 384000:
        raise ValueError('sr must be an integer in [8000, 384000]')
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('expected finite mono audio')
    if (any(isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            for value in (start, end)) or not .2 <= start < end <= len(x)/sr-.2):
        raise ValueError('transition must have 200 ms of context on both sides')
    # Keep one grid on the original timeline, including at 44.1 kHz.
    edges = np.rint(np.arange(int(len(x)*1000/sr)+1)*sr/1000).astype(int)
    energy = np.diff(np.r_[0., np.cumsum(x*x)][edges])/np.diff(edges)
    level = np.convolve(energy, np.ones(20)/20., mode='same')
    a, b = round(start*1000), round(end*1000)
    quiet = min(np.median(level[a-180:a-30]), np.median(level[b+30:b+180]))
    if quiet < 1.e-16:
        raise ValueError('silent context around bow transition')
    low = level[a:b] < quiet*10.**(-1.2)
    indices = np.flatnonzero(np.diff(np.r_[False, low, False].astype(int)))
    span = np.max(indices[1::2]-indices[::2], initial=0)
    if span < 100:
        return 0.
    return min(1., (int(span)-45)*.001)
