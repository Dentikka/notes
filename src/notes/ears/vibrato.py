"""Rate and peak pitch excursion of sustained, monophonic note windows."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from notes.ears.transcribe import pitch_track


@dataclass(frozen=True)
class VibratoWindow:
    center: float
    rate_hz: float | None
    depth_cents: float | None
    support: float
    explained: float


def measure_vibrato(audio, sr, hz, *, start, end):
    """Estimate local vibrato in three windows without retaining phases.

    The supplied interval must be a single held pitch. Fit a separate linear
    drift and a sinusoid in each window. Exclude weak and unreliable fits from
    rate/depth comparisons. A null result need not mean a non-vibrato note.
    """
    x = np.asarray(audio, dtype=float)
    if (x.ndim != 1 or not np.isfinite(x).all() or not isinstance(sr, int) or sr < 8000
            or not np.isfinite((start, end, hz)).all() or not 50 <= hz <= sr/12
            or not 0 <= start < end <= len(x)/sr or end-start < 1.4):
        raise ValueError('expected a finite mono note with at least 1.4 s of sustain')
    track = pitch_track(x, sr, .8*hz, 1.22*hz, hop=round(sr*.005))
    cents = 1200*np.log2(track.f0/hz)
    good = np.isfinite(cents) & (abs(cents) < 100) & (track.level_db > track.level_db.max()-28)
    # Median smoothing on supported neighbours limits isolated YIN errors.
    if good.any():
        cents = median_filter(np.interp(track.t, track.t[good], cents[good]), size=3, mode='nearest')
    result = []
    for center in (.22, .50, .78):
        duration = end-start
        use = abs(track.t-(start+center*duration)) <= min(.38, .21*duration)
        support = float(np.mean(good[use]))
        if support < .8:
            result.append(VibratoWindow(center, None, None, support, 0.))
            continue
        time = track.t[use & good]
        time = time-time.mean()
        y = cents[use & good]
        drift = np.column_stack((np.ones_like(time), time))
        energy = np.sum((y-drift@np.linalg.lstsq(drift, y, rcond=None)[0])**2)
        best, rate, depth = np.inf, None, None
        for f in np.linspace(3., 9., 121):
            phase = 2*np.pi*f*time
            basis = np.column_stack((drift, np.cos(phase), np.sin(phase)))
            weights = np.linalg.lstsq(basis, y, rcond=None)[0]
            residual = np.sum((y-basis@weights)**2)
            if residual < best:
                best, rate, depth = residual, float(f), float(np.hypot(*weights[-2:]))
        explained = float(max(0., 1.-best/max(energy, 1e-12)))
        if explained < .55 or depth < 2.5 or rate in (3., 9.):
            rate, depth = None, None
        result.append(VibratoWindow(center, rate, depth, support, explained))
    return tuple(result)
