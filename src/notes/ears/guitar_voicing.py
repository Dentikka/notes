"""Identify the pitches and likely fingering of an isolated guitar chord."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.signal import find_peaks, resample_poly

from notes.engine.coil import OPEN

_TUNING = OPEN[::-1]


@dataclass(frozen=True)
class GuitarVoicing:
    """Ascending MIDI pitches and candidate shapes, low E to high E."""

    pitches: tuple[int, ...]
    shapes: tuple[tuple[int | None, ...], ...]

    @property
    def frets(self):
        return self.shapes[0]


def _peaks(audio, sr):
    x = np.asarray(audio, dtype=float)
    if type(sr) is not int or not 16000 <= sr <= 192000 or x.ndim != 1 or len(x) < sr*.9:
        raise ValueError("need at least 900 ms of mono audio")
    if not np.isfinite(x).all() or np.max(abs(x)) < 1.e-10:
        raise ValueError("silent or invalid chord")
    y = resample_poly(x, 12000, sr)
    power = np.mean(y[:len(y)//12*12].reshape(-1, 12)**2, axis=1)
    first = int(np.argmax(power > .01*power.max()))
    i = 12*(first+320)
    if i+7800 > len(y):
        raise ValueError("need 970 ms after attack")
    spectrum = abs(np.fft.rfft(y[i:i+7800]*np.hanning(7800), 32768))
    bins = np.fft.rfftfreq(32768, 1/12000)
    idx = find_peaks(spectrum)[0]
    idx = idx[(bins[idx] > 74) & (bins[idx] < 5000)]
    if not len(idx) or spectrum[idx].max() < 1.e-10:
        raise ValueError("no sustained partials")
    db = 20*np.log10(np.maximum(1.e-6, spectrum[idx]/spectrum[idx].max()))
    return 69+12*np.log2(bins[idx]/440.), db


def _pitches(peaks):
    positions, db = peaks
    notes = []
    for key in range(40, 89):
        valid = np.flatnonzero((abs(positions-key) < .42) & (db >= -24))
        if not len(valid):
            continue
        j = valid[db[valid].argmax()]
        # Avoid promoting a lower string's overtone to a new note.
        ratio = np.exp2((positions[j]-np.array([p for _, p in notes]))/12.)
        harmonic = ratio.round()
        if np.any((harmonic >= 2) & (abs(ratio-harmonic) < .025*harmonic)):
            continue
        notes.append((key, positions[j]))
    keys = tuple(k for k, _ in notes)
    if len(keys) == 3:
        # A fourth string a twelfth above the bass falls on its third
        # harmonic. Reconsider a dominant peak only for a compact grip.
        upper = keys[0]+19
        if upper > keys[-1]:
            high = np.max(db[abs(positions-upper) < .42], initial=-60.)
            low = np.max(db[abs(positions-keys[0]) < .42], initial=-60.)
            if high > -2. and high-low > 1.:
                extended = (*keys, upper)
                if any(max(f)-min(f) <= 2 for _, f in _grips(extended)):
                    return extended
    return keys


def _grips(keys):
    for wires in combinations(range(6), len(keys)):
        frets = [k-_TUNING[w] for w, k in zip(wires, keys, strict=True)]
        if min(frets) >= 0 and max(frets) <= 24:
            yield wires, frets


def _signature(peaks, keys, key):
    positions, db = peaks
    tones = key+12*np.log2(np.arange(1, 13))
    others = np.array([k for k in keys if k != key])[:, None]+12*np.log2(np.arange(1, 30))
    levels = np.array([np.max(db[abs(positions-t) < .32], initial=-60.) for t in tones])
    # Mask partials shared with other strings before normalizing the take.
    levels[np.any(abs(others[:, :, None]-tones) < .32, axis=(0, 1))] = np.nan
    if np.isfinite(levels).any():
        levels = (levels-np.nanmax(levels)).clip(-38., 0.)
    return levels


def _distance(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    return float(np.mean(abs(a[mask]-b[mask]))) if mask.sum() >= 3 else 10.


class GuitarVoicingModel:
    """Compact grips without doubled octaves, unisons or crossed voices.

    An empty model uses fret span and skipped strings. Fit per guitar and
    pickup to distinguish the same note on different strings. Only relative
    harmonic levels are retained, never reference audio or phase.
    """

    def __init__(self):
        self._bank = {}

    def to_dict(self):
        """Return JSON-safe calibration levels, with null for masked partials."""
        return {"positions": [
            {"string": 6-i, "fret": key-_TUNING[i],
             "levels": [[float(v) if np.isfinite(v) else None for v in take] for take in takes]}
            for (i, key), takes in sorted(self._bank.items())
        ]}

    @classmethod
    def from_dict(cls, data):
        """Restore the calibration without access to the original takes."""
        model = cls()
        for row in data["positions"]:
            wire, fret = row["string"], row["fret"]
            if type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int or not 0 <= fret <= 24:
                raise ValueError("invalid calibration position")
            i = 6-wire
            position = (i, _TUNING[i]+fret)
            if position in model._bank or not row["levels"]:
                raise ValueError("duplicate or empty position")
            for take in row["levels"]:
                if len(take) != 12 or any(v is not None and not -38. <= v <= 0. for v in take):
                    raise ValueError("expected twelve relative harmonic levels")
                model._bank.setdefault(position, []).append(np.asarray(take, dtype=float))
        return model

    @classmethod
    def fit(cls, takes, sr):
        """Learn from (six frets, mono audio) pairs with known fingering."""
        model = cls()
        for frets, audio in takes:
            if len(frets) != 6 or any(v is not None and (type(v) is not int or not 0 <= v <= 24) for v in frets):
                raise ValueError("expected six frets or None")
            active = [(i, k+f) for i, (k, f) in enumerate(zip(_TUNING, frets, strict=True)) if f is not None]
            keys = [k for _, k in active]
            if not keys or len(set(keys)) != len(keys):
                raise ValueError("need distinct notes")
            peaks = _peaks(audio, sr)
            for i, k in active:
                model._bank.setdefault((i, k), []).append(_signature(peaks, keys, k))
        if not model._bank:
            raise ValueError("empty calibration set")
        return model

    def detect(self, audio, sr):
        """Infer a chord from one stroke with at least 970 ms of sustain.

        Returns None if no playable ascending shape explains the peaks.
        Supply a clean, isolated signal without backing or additional strokes.
        """
        peaks = _peaks(audio, sr)
        keys = _pitches(peaks)
        if not 3 <= len(keys) <= 6:
            return None
        signatures = [_signature(peaks, keys, k) for k in keys]
        ranked = []
        for wires, frets in _grips(keys):
            skips = wires[-1]-wires[0]+1-len(keys)
            cost = max(frets)-min(frets)+2*skips+.04*np.mean(frets)
            shape = [None]*6
            for w, k, f, sig in zip(wires, keys, frets, signatures, strict=True):
                shape[w] = f
                bank = self._bank.get((w, k), ())
                cost += np.median([_distance(sig, row) for row in bank]) if bank else 10.
            ranked.append((cost, tuple(shape)))
        if not ranked:
            return None
        ranked.sort(key=lambda r: r[0])
        return GuitarVoicing(keys, tuple(shape for _, shape in ranked))
