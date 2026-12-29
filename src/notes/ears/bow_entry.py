"""Calibrate how slowly a sustained bowed stroke reaches full level."""

import numpy as np

from notes.ears.timbre import _aligned


def bow_rise(audio, sr, *, threshold_db=-24.):
    """Return seven relative RMS levels (dB) and time to -6 dB (ms).

    Start within 250 ms of the bow and supply at least 1.15 seconds.
    The plateau is the median 20 ms RMS at 650–1150 ms. Pad the left
    boundary so the first window can precede a synthetic zero-time note.
    Reject isolated peaks by requiring 12 crossings in a 15 ms span.
    """
    x = np.atleast_2d(np.asarray(audio, dtype=float))
    if type(sr) is not int or sr < 16000 or x.ndim != 2 or len(x) not in (1, 2) or not np.isfinite(x).all():
        raise ValueError("expected finite mono or stereo audio sampled at 16000 Hz or higher")
    if x.shape[1] < round(1.15*sr) or not -45 <= threshold_db < -6:
        raise ValueError("need a sustained bow and a threshold in [-45,-6) dB")
    span = min(1600, max(1150, x.shape[1]*1000//sr))
    edges = np.rint(np.arange(span+1)*sr/1000).astype(int)
    power = np.mean(x[:, :edges[-1]]**2, axis=0)
    ms = np.add.reduceat(power, edges[:-1])/np.diff(edges)
    smooth = np.convolve(np.pad(ms, (100, 0)), np.ones(20)/20, "valid")
    db = 10*np.log10(1.e-14+smooth)
    plateau = np.median(db[750:1231])
    if plateau < -100:
        raise ValueError("missing sustained level")
    db -= plateau

    def crossing(limit):
        hits = np.flatnonzero(np.convolve((db >= limit).astype(int), np.ones(15), "valid") >= 12)
        if not hits.size:
            raise ValueError("missing threshold crossing")
        return int(hits[0])

    start = crossing(threshold_db)
    if start+700 > len(db):
        raise ValueError("bow starts too late")
    cuts = (0, 25, 50, 100, 200, 300, 500, 700)
    levels = tuple(float(db[start+a:start+b].mean()) for a, b in zip(cuts[:-1], cuts[1:], strict=True))
    return levels, crossing(-6.)-start


def entry_levels(audio, sr):
    """First three RMS levels in dB relative to 450–750 ms after onset."""
    x = np.atleast_2d(np.asarray(audio, dtype=float))
    if type(sr) is not int or sr < 16000 or x.ndim != 2 or len(x) not in (1, 2) or not np.isfinite(x).all():
        raise ValueError("expected finite mono or stereo audio sampled at 16000 Hz or higher")
    z = _aligned(x, sr, .75, reference=True)
    reference = np.mean(z[:, round(.45*sr):]**2)
    if reference < 1.e-6:
        raise ValueError("need a sustained bow after the attack")
    levels = []
    for a, b in ((0., .025), (.025, .05), (.05, .08)):
        power = np.mean(z[:, round(a*sr):round(b*sr)]**2)
        levels.append(float(10*np.log10(max(1.e-8, power/reference))))
    return tuple(levels)


def fit_pressure_rise(triples):
    """Estimate pressure_rise from (pitch, reference, normal, slow) rows.

    Each level triple comes from entry_levels. Render the same sustained
    note with pressure_rise 0 and 1, holding velocity, seed and string
    fixed. Ignore windows with less than 1 dB of usable control range.
    """
    estimates = {}
    for key, ref, normal, slow in triples:
        if type(key) is not int or not 0 <= key <= 127:
            raise ValueError("expected MIDI pitch")
        levels = np.asarray([ref, normal, slow], dtype=float)
        if levels.shape != (3, 3) or not np.isfinite(levels).all():
            raise ValueError("need three finite entry level triples")
        target, start, end = levels
        usable = start-end >= 1.
        if usable.any():
            ratios = (start[usable]-target[usable])/(start[usable]-end[usable])
            estimates.setdefault(key, []).append(np.median(ratios))
    if len(estimates) < 3:
        raise ValueError("need three distinct pitches with measurable pressure response")
    return float(np.clip(np.median([np.median(v) for v in estimates.values()]), 0., 1.))
