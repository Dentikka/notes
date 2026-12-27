"""Identify narrow spectral peaks shared by many different recorded notes.

This is an analysis diagnostic. It does not filter audio or classify a
persistent line as interference. Include diverse pitches and independent
performances in the calibration set to avoid learning a sustained overtone.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.signal import find_peaks


def _power(segment: np.ndarray, size: int) -> np.ndarray:
    x = np.asarray(segment)
    if x.shape != (size,) or np.iscomplexobj(x) or not np.isfinite(x).all():
        raise ValueError(f'expected {size} finite real mono samples')
    scale = np.max(np.abs(x.astype(float)))
    if scale == 0.:
        raise ValueError('silent segment')
    power = abs(np.fft.rfft(x/scale*np.hanning(size)))**2
    if not power.any():
        raise ValueError('silent window')
    return power


@dataclass(frozen=True)
class LineShare:
    """Fractions of spectral power and bins within the requested band."""
    power: float
    coverage: float
    neighbour_power: float
    neighbour_coverage: float


@dataclass(frozen=True)
class SharedLines:
    """Frequency bins selected on a separate batch with a common FFT grid."""
    sr: int
    samples: int
    recordings: int
    bins: tuple[int, ...]
    votes: tuple[int, ...]

    @property
    def frequencies(self) -> tuple[float, ...]:
        return tuple(i*self.sr/self.samples for i in self.bins)

    def measure(self, segment: np.ndarray, low: float, high: float) -> LineShare:
        """Measure ±2 bins around each peak within [low, high) in Hz.

        Controls use the same neighbourhoods shifted by ±6 bins. Report
        coverage separately because edges or overlaps can change bin counts.
        Segment duration and sample rate must match the calibration grid.
        """
        if not 0 <= low < high <= self.sr/2:
            raise ValueError('invalid frequency band')
        p = _power(segment, self.samples)
        f = np.fft.rfftfreq(self.samples, 1/self.sr)
        band = (f >= low) & (f < high)
        total = p[band].sum()
        if total <= 0.:
            raise ValueError('band has no measurable power')

        def share(offset):
            centres = np.asarray(self.bins, dtype=int)+offset
            mask = np.zeros(len(p), dtype=bool)
            mask[centres[(centres >= 0) & (centres < len(p))]] = True
            hits = maximum_filter1d(mask, 5, mode='constant') & band
            return float(p[hits].sum()/total), float(hits.sum()/band.sum())

        pos, neg = share(6), share(-6)
        return LineShare(*share(0), (pos[0]+neg[0])/2, (pos[1]+neg[1])/2)


def find_shared_lines(segments: Iterable[np.ndarray], sr: int, *, support: float = .75) -> SharedLines:
    """Find fixed-frequency peaks with one vote per mono recording.

    Supply equal-length excerpts (e.g. 400 ms from the release of each
    sustained note). Each peak must exceed 16 times the median power over
    21 bins. Allow one bin of drift. Prefer exact matches to break ties.
    The first and last ten bins are excluded from peak detection.
    """
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or sr <= 0:
        raise ValueError('sr must be a positive integer')
    if isinstance(support, (bool, np.bool_)) or not .5 < support <= 1.:
        raise ValueError('support must be in (.5, 1]')
    count = 0
    for segment in segments:
        if count == 0:
            samples = np.asarray(segment).size
            if samples < 64:
                raise ValueError('expected at least 64 samples')
            votes = np.zeros(samples//2+1, dtype=int)
            exact = np.zeros_like(votes)
        p = _power(segment, samples)
        peaks = find_peaks(p)[0]
        peaks = peaks[(peaks >= 10) & (peaks < len(p)-10)]
        floor = np.maximum(median_filter(p, 21)[peaks], p.max()*1e-14)
        peaks = peaks[p[peaks] > 16*floor]
        marks = np.zeros_like(votes)
        marks[peaks] = 1
        exact += marks
        votes += maximum_filter1d(marks, 3)
        count += 1
    if count < 3:
        raise ValueError('expected at least three calibration recordings')
    rank = votes+exact/(count+1.)
    bins = find_peaks(rank, height=ceil(count*support), distance=4)[0]
    return SharedLines(int(sr), samples, count, tuple(map(int, bins)), tuple(map(int, votes[bins])))
