"""Estimate open-string stiffness from upper partials of isolated steel plucks."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from notes.engine.instruments.strings import _STANDARD_TUNING
from notes.engine.steel import STIFFNESS


@dataclass(frozen=True)
class SteelDispersion:
    open_stiffness: tuple[float, ...]
    frets_used: tuple[int, ...]
    rejected: int


def steel_stiffness(audio, sr, string, fret):
    """Fit tuning and stiffness together, excluding the fundamental.

    Supply a mono note aligned at the pluck. The fundamental can be
    displaced by body coupling, especially on the lowest strings.
    Return the equivalent open-string coefficient or None if unresolved.
    """
    if type(string) is not int or not 1 <= string <= 6 or type(fret) is not int or not 0 <= fret <= 20:
        raise ValueError("expected string 1..6 and fret 0..20")
    x = np.asarray(audio, dtype=float)
    if type(sr) is not int or sr < 16000 or x.ndim != 1 or len(x) < .51*sr or not np.isfinite(x).all():
        raise ValueError("expected at least 510 ms of finite mono audio")
    y = x[round(.11*sr):round(.51*sr)]
    n = 1 << (3*len(y)-1).bit_length()
    p = abs(np.fft.rfft(y*np.hanning(len(y)), n))
    peak = p.max()
    if peak < 1.e-10:
        return None
    hz = 440.*2**((_STANDARD_TUNING[6-string]+fret-69)/12.)
    f = np.fft.rfftfreq(n, 1./sr)
    numbers, cents = [], []
    for order in range(2, 15):
        if (order+.35)*hz > min(.47*sr, 7900.):
            break
        band = np.flatnonzero(abs(f-hz*order) < .34*hz)
        j = band[np.argmax(p[band])]
        if j in (band[0], band[-1]) or p[j] < max(.003*peak, 8*np.median(p[band])):
            continue
        a, b, c = np.log(p[j-1:j+2]+1.e-20)
        if a-2*b+c >= 0:
            continue
        at = (j+.5*(a-c)/(a-2*b+c))*sr/n
        numbers.append(order)
        cents.append(1200*np.log2(at/(order*hz)))
    if len(numbers) < 4:
        return None
    h = np.array(numbers)

    def errors(v):
        return v[0]+600*np.log2(1.+v[1]*1.e-5*h*h)-cents

    fit = least_squares(errors, [0., 3.], bounds=([-50., -1.], [50., 250.]), loss="soft_l1")
    if not fit.success or fit.x[1] < 0 or np.count_nonzero(abs(fit.fun) < 2.) < 4:
        return None
    stiffness = fit.x[1]*1.e-5/2**(fret/6.)
    return float(stiffness) if stiffness <= .001 else None


def fit_steel_dispersion(notes, sr):
    """Pool (string, fret, mono audio) by fret, then by string.

    Retain the original coefficient below three supported frets per string.
    """
    groups = [defaultdict(list) for _ in range(6)]
    rejected = 0
    for string, fret, audio in notes:
        value = steel_stiffness(audio, sr, string, fret)
        if value is None:
            rejected += 1
        else:
            groups[string-1][fret].append(value)
    values = tuple(float(np.median([np.median(takes) for takes in group.values()]))
                   if len(group) >= 3 else float(STIFFNESS[i]) for i, group in enumerate(groups))
    return SteelDispersion(values, tuple(map(len, groups)), rejected)
