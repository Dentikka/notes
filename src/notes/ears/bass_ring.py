"""Cross-technique bass string loss measurements from isolated plucks."""

import numpy as np

from notes.engine.bass import OPEN

_TIMES = np.array([.16, .42, .68, .94, 1.20])


def _levels(audio, sr, hz):
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < round(1.30*sr) or not np.isfinite(x).all():
        raise ValueError("need 1.30 seconds of finite mono bass audio")
    half = round(sr*4096/44100)
    n = 1 << (4*half-1).bit_length()
    f = np.fft.rfftfreq(n, 1/sr)
    window = np.hanning(2*half)
    rows = []
    for t in _TIMES:
        i = round(t*sr)
        p = abs(np.fft.rfft(x[i-half:i+half]*window, n))**2
        if p.sum() < 1.e-12:
            raise ValueError("silent analysis window")
        bands = [p[abs(f-h*hz) < min(.42*hz, 14+.014*h*hz)].sum() for h in range(1, 9)]
        rows.append(10*np.log10(1.e-12+np.array([*bands, p.sum()])))
    return np.array(rows)[:, :8]-rows[0][-1]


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
        a, b = (_levels(z, sr, hz) for z in (ref, syn))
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
