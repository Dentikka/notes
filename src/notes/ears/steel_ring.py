"""Fit steel-string modal losses from paired isolated plucks."""

import numpy as np

from notes.engine.instruments.strings import _STANDARD_TUNING

_TIMES = np.array([.14, .39, .69, 1., 1.33])


def fit_fret_balance(notes, sr):
    """Estimate relative early partial gains for SteelGuitar.concert.

    Supply (string, fret, recorded, synthesized) pairs of aligned mono
    plucks with at least 200 ms after onset. Repeat a position with
    different synthetic seeds to average over the pick and polarization.
    """
    if type(sr) is not int or sr < 24000:
        raise ValueError('need sample rate >= 24000 Hz')
    size = 1 << (round(.2*sr)-1).bit_length()
    freq = np.fft.rfftfreq(size, 1/sr)

    def levels(x, hz):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or len(x) < round(.2*sr) or not np.isfinite(x).all():
            raise ValueError('expected 200 ms of finite mono signal')
        values = []
        for start, end in ((.025, .10), (.10, .20)):
            y = x[round(start*sr):round(end*sr)]
            p = abs(np.fft.rfft(y*np.hanning(len(y)), size))**2
            bands = np.array([p[abs(freq-hz*k) < .30*hz].sum() for k in range(1, 11)])
            if bands.sum() < 1.e-14:
                raise ValueError('silent pluck')
            values.append(10*np.log10(np.maximum(1.e-4, bands/bands.sum())))
        return np.mean(values, axis=0)

    positions = {}
    for wire, fret, ref, syn in notes:
        if type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int or not 0 <= fret <= 20:
            raise ValueError('expected string 1..6 and fret 0..20')
        hz = 440.*2**((_STANDARD_TUNING[6-wire]+fret-69)/12.)
        delta = levels(ref, hz)-levels(syn, hz)
        positions.setdefault((wire, fret), []).append(delta)
    if not positions:
        raise ValueError('no plucks')
    return tuple((w, f, *np.clip(.75*np.median(takes, axis=0), -9., 9.).tolist())
                 for (w, f), takes in sorted(positions.items()))


def _levels(x, sr, hz):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < round(1.4*sr) or not np.isfinite(x).all():
        raise ValueError("need 1.4 seconds of finite mono audio from the pluck")
    half = round(.06*sr)
    n = 1 << (round(.3*sr)-1).bit_length()
    f = np.fft.rfftfreq(n, 1/sr)
    window = np.hanning(2*half)
    rows = []
    for centre in _TIMES:
        i = round(centre*sr)
        p = abs(np.fft.rfft(x[i-half:i+half]*window, n))**2
        rows.append([p[abs(f-h*hz) < min(.42*hz, 26+.015*h*hz)].sum() for h in range(1, 11)])
    if max(rows[0]) < 1.e-10:
        raise ValueError("silent initial window")
    level = 10*np.log10(1.e-16+np.array(rows))
    return level-level[0].max()


def fit_fret_losses(notes, sr):
    """Fit (string, fret, H1 ... H10) dB/s rows for SteelGuitar.concert.

    Each item is (string, fret, aligned reference, aligned uncorrected
    synthesis) with one sustained pluck at matching touch. Ignore modes
    initially below -35 dB on either side. Use median rates across takes.
    """
    if type(sr) is not int or sr < 24000:
        raise ValueError("need sample rate >= 24000 Hz")
    by_position = {}
    elapsed = _TIMES[1:]-_TIMES[0]
    for wire, fret, ref, syn in notes:
        if type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int or not 0 <= fret <= 20:
            raise ValueError("expected string 1..6 and fret 0..20")
        hz = 440.*2**((_STANDARD_TUNING[6-wire]+fret-69)/12.)
        a, b = (_levels(z, sr, hz) for z in (ref, syn))
        valid = (a[0] > -35) & (b[0] > -35)
        delta = np.maximum(b[1:], -55)-b[0] - (np.maximum(a[1:], -55)-a[0])
        rates = elapsed @ delta / (elapsed @ elapsed + .48)
        takes = by_position.setdefault((wire, fret), [[] for _ in range(10)])
        for k in np.flatnonzero(valid):
            takes[k].append(rates[k])
    if not by_position:
        raise ValueError("no plucks")
    result = []
    for (wire, fret), takes in sorted(by_position.items()):
        rates = [np.median(part) if part else 0. for part in takes]
        result.append((wire, fret, *map(float, np.clip(rates, -6., 8.).round(3))))
    return tuple(result)
