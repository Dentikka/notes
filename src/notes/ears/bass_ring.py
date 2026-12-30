"""Cross-technique bass string loss measurements from isolated plucks."""

import numpy as np

from notes.engine.bass import OPEN, STYLES
from notes.engine.bass_profile import LIMITS, SIZE

_TIMES = np.array([.16, .42, .68, .94, 1.20])


def _levels(audio, sr, hz, *, count=8, times=_TIMES):
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < round((times[-1]+.1)*sr) or not np.isfinite(x).all():
        raise ValueError("expected finite mono bass audio through the last measurement window")
    half = round(sr*4096/44100)
    n = 1 << (4*half-1).bit_length()
    f = np.fft.rfftfreq(n, 1/sr)
    window = np.hanning(2*half)
    rows = []
    for t in times:
        i = round(t*sr)
        p = abs(np.fft.rfft(x[i-half:i+half]*window, n))**2
        if p.sum() < 1.e-12:
            raise ValueError("silent analysis window")
        bands = [p[abs(f-h*hz) < min(.42*hz, 14+.014*h*hz)].sum() for h in range(1, count+1)]
        rows.append(10*np.log10(1.e-12+np.array([*bands, p.sum()])))
    return np.array(rows)


def fit_bass_voicing(notes, sr):
    """Estimate a studio bass_profile from isolated, aligned pairs.

    Pass (technique, string, fret, reference, synthesis) tuples with
    at least 520 ms of audio after onset. Match active pickup and touch.
    Render with the desired fret losses but without a previous bass_profile.
    Each fret/string position has one vote, regardless of take count.
    Unmeasured techniques and the post-filter controls remain neutral.
    """
    if type(sr) is not int or sr < 16000:
        raise ValueError("sample rate must be at least 16000 Hz")
    groups = {name: {} for name in STYLES}
    for mode, wire, fret, ref, syn in notes:
        if mode not in groups or mode == 'mute':
            raise ValueError("expected an unmuted bass technique")
        if type(wire) is not int or not 1 <= wire <= 4 or type(fret) is not int or not 0 <= fret <= 24:
            raise ValueError("expected string 1..4 and fret 0..24")
        hz = 440.*2**((OPEN[wire-1]+fret-69)/12.)
        a = np.array([_levels(z, sr, hz, count=10, times=_TIMES[:2]) for z in (ref, syn)])
        relative = (a[:, :, :-1]-a[:, :, -1:]).clip(-45.)
        delta = (relative[0]-relative[1]).mean(axis=0)
        groups[mode].setdefault((wire, fret), []).append(delta)
    if not any(groups.values()):
        raise ValueError("no notes")
    profile = np.zeros((len(STYLES), SIZE))
    for i, positions in enumerate(groups.values()):
        if not positions:
            continue
        if len(positions) < 3:
            raise ValueError("need three distinct positions per technique")
        residuals = [np.median(takes, axis=0) for takes in positions.values()]
        limits = np.array(LIMITS[:10])
        profile[i, :10] = np.clip(.85*np.median(residuals, axis=0), -limits, limits)
    return tuple(tuple(map(float, row)) for row in profile.round(3))


def fit_string_voicing(notes, sr):
    """Estimate residual harmonic gains for each played bass string and touch.

    Pass the same aligned tuples as fit_bass_voicing, with synthesis from
    the intended bass_profile and no string_voicing. At least three distinct
    frets are needed per observed pair. Missing pairs remain unchanged.
    """
    groups = {}
    for note in notes:
        mode, wire, *_ = note
        if type(wire) is not int or not 1 <= wire <= 4:
            raise ValueError("expected string 1..4")
        groups.setdefault(wire, []).append(note)
    if not groups:
        raise ValueError("no notes")
    rows = []
    for wire, takes in groups.items():
        profile = fit_bass_voicing(takes, sr)
        used = {note[0] for note in takes}
        rows.extend((mode, wire, *profile[i][:10]) for i, mode in enumerate(STYLES) if mode in used)
    return tuple(sorted(rows))


def fit_bass_losses(notes, sr):
    """Fit per-position decay for unmuted BassGuitar.studio or roundwound.

    Supply (string, fret, aligned reference, aligned synthesis) pairs at
    matching pitch and articulation. String 1 is G. Leave weak partials
    unchanged and combine repeated measurements by their median.
    """
    if type(sr) is not int or sr < 16000:
        raise ValueError("sample rate must be at least 16000 Hz")
    offsets = _TIMES[1:]-_TIMES[0]
    groups = {}
    for wire, fret, ref, syn in notes:
        if type(wire) is not int or not 1 <= wire <= 4 or type(fret) is not int or not 0 <= fret <= 24:
            raise ValueError("expected string 1..4 and fret 0..24")
        hz = 440.*2**((OPEN[wire-1]+fret-69)/12.)
        pair = np.array([_levels(z, sr, hz) for z in (ref, syn)])
        a, b = pair[:, :, :8]-pair[:, :1, -1:]
        keep = (a[0] > -35) & (b[0] > -35)
        difference = (b[1:].clip(-55)-b[0]) - (a[1:].clip(-55)-a[0])
        rates = offsets @ difference / (offsets @ offsets + .4)
        takes = groups.setdefault((wire, fret), [[] for _ in range(8)])
        for k in np.flatnonzero(keep):
            takes[k].append(rates[k])
    if not groups:
        raise ValueError("no notes")
    result = []
    for (wire, fret), takes in sorted(groups.items()):
        rates = [np.median(part) if part else 0. for part in takes]
        result.append((wire, fret, *map(float, np.clip(rates, -5., 6.).round(3))))
    return tuple(result)
