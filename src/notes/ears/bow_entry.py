"""Calibrate how slowly a sustained bowed stroke reaches full level."""

import numpy as np
from scipy.signal import butter, sosfilt

from notes.ears.timbre import _aligned


def bow_engagement(audio, sr, hz):
    """Measure an isolated upper-string stroke against its pitched plateau.

    Return seconds from a sustained -20 dB crossing to -6 dB, then
    five harmonic levels in dB over 0–25, 25–60, 60–120, 120–240 and
    240–400 ms. Require at least 750 ms of sound after onset. The
    first four partials locate the attack; the first six measure it.
    """
    x = np.asarray(audio)
    if (type(sr) is not int or not 22050 <= sr <= 96000 or x.ndim != 1
            or x.dtype.kind != 'f' or not np.isfinite(x).all() or len(x) < .75*sr
            or isinstance(hz, (bool, np.bool_)) or not isinstance(hz, (int, float, np.integer, np.floating))
            or not 450 <= hz <= min(.079*sr, 2000.)):
        raise ValueError("expected a mono sustain and six resolved upper-string harmonics")
    width = round(.020*sr)
    size = 1 << (2*width-1).bit_length()
    segment = np.r_[np.zeros(width), x[:round(1.35*sr)]]
    frames = np.lib.stride_tricks.sliding_window_view(segment, width)
    grid = np.rint(np.arange(271)*(.005*sr)).astype(int)
    frames = frames[grid[grid < len(frames)]]
    freq = np.fft.rfftfreq(size, 1./sr)
    power = abs(np.fft.rfft(frames*np.hanning(width), size))**2
    modes = np.stack([power[:, abs(freq-j*hz) < max(90., j*hz*.035)].sum(1) for j in range(1, 7)], axis=1)
    energy = modes[:, :4].sum(1)
    scale = np.percentile(energy, 85)
    hits = np.flatnonzero(np.convolve((energy > .01*scale).astype(int), np.ones(5), "valid") >= 4)
    if (not len(hits) or hits[0]+144 > len(energy) or scale < 1.e-14
            or scale < .02*np.percentile(power.sum(1), 85)):
        raise ValueError("no sustained pitched onset")
    start = hits[0]
    plateau = np.median(energy[start+84:start+144])
    rise = np.flatnonzero(np.convolve((energy[start:] > .25*plateau).astype(int), np.ones(6), "valid") >= 5)
    if not len(rise) or plateau < .01*scale:
        raise ValueError("no stable pitched plateau")
    level = modes[start:].sum(1)
    anchor = level[84:144].mean()
    edges = (0, 5, 12, 24, 48, 80)
    db = [10.*np.log10(max(1.e-8, level[a:b].mean()/anchor)) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return (float(rise[0])*.005, *map(float, db))


def fit_violin_attack_times(rows, times, *, default=.12):
    """Choose one attack per velocity from matched bow_engagement measurements.

    Rows are (MIDI key, velocity, reference, previews), with one preview
    per candidate time. Give each pitch equal weight. Require improvement
    of at least one 5 ms frame and lower level error on a majority of
    pitches before selecting the lowest mean level error.
    """
    times = tuple(times)
    if (not times or default not in times or len(set(times)) != len(times)
            or any(type(t) not in (int, float) or not .01 <= t <= .5 for t in times)):
        raise ValueError("expected distinct candidate times in [.01,.5] including the default")
    groups = {}
    for key, velocity, reference, previews in rows:
        if type(key) is not int or not 0 <= key <= 127 or type(velocity) not in (int, float) or not 0 < velocity <= 1:
            raise ValueError("expected MIDI key and normalized velocity")
        x = np.asarray([reference, *previews], dtype=float)
        if x.shape != (len(times)+1, 6) or not np.isfinite(x).all() or np.any(x[:, 0] < 0):
            raise ValueError("expected six measurements for reference and each preview")
        groups.setdefault(velocity, {}).setdefault(key, []).append(abs(x[1:]-x[0]))
    if not groups or len(groups) > 16 or any(len(group) < 3 for group in groups.values()):
        raise ValueError("need 1..16 velocities with at least three pitches each")
    selected = []
    for velocity, group in sorted(groups.items()):
        losses = np.stack([np.mean(takes, axis=0) for takes in group.values()])
        error = losses.mean(axis=0)
        base = times.index(default)
        levels = losses[:, :, 1:].mean(axis=2)
        improved = (levels < levels[:, base:base+1]).mean(axis=0) > .5
        eligible = np.flatnonzero(improved & (error[base, 0]-error[:, 0] >= .005-1.e-12))
        eligible = np.append(eligible, base)
        best = min(eligible, key=lambda i: (error[i, 1:].mean(), abs(times[i]-default)))
        selected.append((float(velocity), float(times[best])))
    return tuple(selected)


def _violin_entry(audio, sr, key):
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < round(.75*sr) or not np.isfinite(x).all():
        raise ValueError("expected finite mono violin audio with at least 750 ms of sustain")
    hz = 440.*2**((key-69)/12)
    tone = sosfilt(butter(2, [.87*hz, 1.13*hz], fs=sr, btype="bandpass", output="sos"), x)
    hop = round(.002*sr)
    n = min(len(x)//hop, 550)
    power = np.mean(tone[:n*hop].reshape(n, hop)**2, axis=1)
    if power.max() < 1.e-14:
        raise ValueError("missing violin attack")
    start = hop*int(np.argmax(power >= power.max()*.05**2))
    if len(x)-start < round(.75*sr):
        raise ValueError("need 750 ms after violin onset")
    f = np.fft.rfftfreq(sr, 1./sr)
    energies = []
    for left, right in ((0., .04), (.04, .08), (.08, .15), (.15, .25), (.50, .75)):
        y = x[start+round(left*sr):start+round(right*sr)]
        w = np.hanning(len(y))
        p = abs(np.fft.rfft(w*y, sr))**2/(sr*np.sum(w*w))
        energies.append((p[(f >= 500) & (f < 7500)].sum(), p[(f >= 160) & (f < 400)].sum()))
    if energies[-1][0] < 1.e-14:
        raise ValueError("missing violin sustain")
    levels = 10.*np.log10(np.maximum(1.e-10, np.asarray(energies)/energies[-1][0]))
    return np.r_[levels[:4, 0], np.maximum(-45., levels[:4, 1]-levels[:4, 0])]


def fit_violin_entry(notes, sr):
    """Fit Violin.entry_profile from (key, velocity, recording, preview).

    Compare unlinked, sustained strokes from the same player and mic.
    Render the previews with no existing entry_profile. Each velocity
    needs at least four distinct keys. Repeated takes share a pitch vote.
    """
    if type(sr) is not int or not 16000 <= sr <= 96000:
        raise ValueError("expected 16–96 kHz")
    groups = {}
    for key, touch, ref, preview in notes:
        if type(key) is not int or not 74 <= key <= 105 or type(touch) not in (int, float) or not 0 < touch <= 1:
            raise ValueError("expected high violin pitch and velocity")
        delta = _violin_entry(ref, sr, key)-_violin_entry(preview, sr, key)
        groups.setdefault(touch, {}).setdefault(key, []).append(delta)
    if not groups or any(len(group) < 4 for group in groups.values()):
        raise ValueError("need at least four distinct pitches per velocity")
    result = []
    limits = np.repeat([8., 12.], 4)
    for touch, keys in sorted(groups.items()):
        values = np.array([np.median(takes, axis=0) for takes in keys.values()])
        median = np.median(values, axis=0)
        agreement = np.mean(values*np.sign(median) > 0., axis=0)
        levels = np.where(agreement >= .7, np.clip(.85*median, -limits, limits), 0.)
        result.append((float(touch), *levels.tolist()))
    return tuple(result)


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
