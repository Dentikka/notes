"""Pitch-selective spill in a single held piano note."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KeyboardEnergy:
    """Relative energies of target keys and nearby comparison bands in dB."""
    keys: tuple[int, ...]
    centers_db: tuple[float, ...]
    between_db: tuple[float, ...]
    contrast_db: float
    excess_db: float
    center_db: float


def keyboard_energy(x, sr: int, pitch: int, *, a4=440., start=.15, end=1.8) -> KeyboardEnergy:
    """Compare unplayed-key frequencies to offsets of ±50 cents.

    The mono input starts at the strike. Frequencies of the struck key
    and its nominal harmonics are screened with a wide guard. This is a
    diagnostic, not source separation. Room reflections, instrumental
    inharmonicity, tuning and transients can all affect the result.
    """
    raw = np.asarray(x)
    if (raw.ndim != 1 or np.iscomplexobj(raw) or not np.isfinite(raw).all()
            or isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or sr < 8000):
        raise ValueError('expected mono audio at 8 kHz or above')
    if (type(pitch) is not int or not 21 <= pitch <= 108 or not 380. <= a4 <= 500.
            or not np.isfinite([start, end]).all() or start < 0. or not .5 <= end-start <= 2.
            or end > len(raw)/sr):
        raise ValueError('invalid piano key, tuning or analysis interval')
    signal = raw.astype(float)
    ref = np.mean(signal[round(.05*sr):round(.20*sr)]**2)
    if not np.isfinite(ref) or ref < 1.e-16:
        raise ValueError('silent or invalid early anchor')
    segment = signal[round(start*sr):round(end*sr)]
    window = np.hanning(len(segment))
    n = 2*sr
    # Power in each one-sided bin relative to the same early RMS anchor.
    power = 2.*abs(np.fft.rfft(window*segment, n=n))**2/(ref*n*(window@window))
    f0 = a4*2.**((pitch-69)/12.)
    keys = np.arange(48, 85)
    centers = a4*2.**((keys-69)/12.)
    nearest = np.maximum(1., np.rint(centers/f0))*f0
    keep = abs(centers-nearest) > np.maximum(9., .049*centers)
    keys, centers = keys[keep], centers[keep]
    if len(keys) < 3:
        raise ValueError('insufficient isolated receiver bands')
    radius = np.clip(centers*.004, 1.7, centers*.014)

    def energy(shift):
        target = centers*2.**(shift/12.)
        low = np.ceil((target-radius)*2).astype(int)
        high = np.floor((target+radius)*2).astype(int)
        # Match the density even when the fractional bin boundary changes.
        return np.array([power[a:b+1].mean() for a, b in zip(low, high, strict=True)])*4*radius

    direct = energy(0.)
    between = (energy(-.5)+energy(.5))*.5
    # Bound very quiet estimates symmetrically at -80 dB. A silent
    # synthetic tail has zero selectivity, not arbitrary numerical peaks.
    a = 10.*np.log10(1.e-8+direct)
    b = 10.*np.log10(1.e-8+between)
    return KeyboardEnergy(tuple(map(int, keys)), tuple(map(float, a)), tuple(map(float, b)),
                          float(np.median(a-b)), float(10*np.log10(1.e-8+np.maximum(0., direct-between).sum())),
                          float(np.median(a)))
