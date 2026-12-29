"""Estimate open-string stiffness from upper partials of isolated steel plucks."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from notes.ears.note_onset import pluck_onset
from notes.engine.bass import OPEN as BASS
from notes.engine.bass import STIFFNESS_SCALE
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
    return _stiffness(audio, sr, _STANDARD_TUNING[6-string], fret, .11, .51)


def bass_stiffness(audio, sr, string, fret):
    """Estimate the open coefficient from a sustained standard-tuning bass pluck."""
    if type(string) is not int or not 1 <= string <= 4 or type(fret) is not int or not 0 <= fret <= 24:
        raise ValueError("expected string 1..4 and fret 0..24")
    return _stiffness(audio, sr, BASS[string-1], fret, .16, .86)


def _stiffness(audio, sr, open_pitch, fret, start, end):
    x = np.asarray(audio, dtype=float)
    if type(sr) is not int or sr < 16000 or x.ndim != 1 or len(x) < end*sr or not np.isfinite(x).all():
        raise ValueError(f"expected at least {round(1000*end)} ms of finite mono audio")
    y = x[round(start*sr):round(end*sr)]
    n = 1 << (3*len(y)-1).bit_length()
    p = abs(np.fft.rfft(y*np.hanning(len(y)), n))
    peak = p.max()
    if peak < 1.e-10:
        return None
    hz = 440.*2**((open_pitch+fret-69)/12.)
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


def fit_steel_dispersion(notes, sr, *, align=False):
    """Pool (string, fret, mono audio) by fret, then by string.

    Retain the original coefficient below three supported frets per string.
    """
    return _pool(notes, sr, steel_stiffness, STIFFNESS, align=align)


def fit_bass_dispersion(notes, sr, *, align=False):
    """Pool isolated (string, fret, mono audio) bass plucks in G, D, A, E order.

    Below three supported frets retain the default Studio coefficient.
    Use a single bass. Trim to the strike or set align=True to locate it.
    """
    return _pool(notes, sr, bass_stiffness, np.array(STIFFNESS_SCALE)*5.e-5, consensus=True, align=align)


def _consistent_frets(group):
    """Find a common scale across frets before averaging unlike techniques.

    Weak upper partials can produce a second cluster near zero. Give
    each fret one vote and require a majority before rejecting outliers.
    """
    candidates = np.unique([b for values in group.values() for b in values if b > 0.])
    if not len(candidates):
        return group
    votes = []
    for values in group.values():
        distances = abs(np.log(np.maximum(values, 1.e-12)[:, None]/candidates))
        votes.append(np.exp(-.5*(distances.min(0)/.12)**2))
    center = candidates[np.argmax(np.sum(votes, axis=0))]
    selected = {fret: [b for b in values if center/1.3 <= b <= center*1.3] for fret, values in group.items()}
    kept = {fret: values for fret, values in selected.items() if values}
    return kept if len(kept) >= 3 and 2*len(kept) > len(group) else group


def _pool(notes, sr, estimate, defaults, *, consensus=False, align=False):
    if type(align) is not bool:
        raise ValueError("align must be boolean")
    groups = [defaultdict(list) for _ in defaults]
    rejected = 0
    for string, fret, audio in notes:
        if align:
            bass = estimate is bass_stiffness
            if (type(string) is not int or not 1 <= string <= len(defaults)
                    or type(fret) is not int or not 0 <= fret <= (24 if bass else 20)):
                raise ValueError("invalid string or fret")
            pitch = (BASS[string-1] if bass else _STANDARD_TUNING[6-string])+fret
            onset = pluck_onset(audio, sr, 440.*2**((pitch-69)/12.))
            if onset is None or len(audio)-onset < (.86 if bass else .51)*sr:
                rejected += 1
                continue
            audio = audio[onset:]
        value = estimate(audio, sr, string, fret)
        if value is None:
            rejected += 1
        else:
            groups[string-1][fret].append(value)
    if consensus:
        count = sum(len(takes) for group in groups for takes in group.values())
        groups = [_consistent_frets(group) for group in groups]
        rejected += count - sum(len(takes) for group in groups for takes in group.values())
    values = tuple(float(np.median([np.median(takes) for takes in group.values()]))
                   if len(group) >= 3 else float(defaults[i]) for i, group in enumerate(groups))
    return SteelDispersion(values, tuple(map(len, groups)), rejected)
