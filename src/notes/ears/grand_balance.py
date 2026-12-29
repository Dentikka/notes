"""Key balance from isolated piano strikes at a common recording gain."""
from dataclasses import dataclass, fields

import numpy as np

from notes.engine.instruments.orchestral import Piano
from notes.engine.instruments.voiced_piano import PianoAnchor, VoicedPiano


def fit_grand_pair(takes, sr):
    """Estimate a mono-compatible pair_profile from isolated stereo sustains.

    Pass (representative MIDI key, channels-first float audio) pairs at
    key-down. For close chords use the middle key. Repeated notes at one
    pitch share a vote. Return only positions and relative side energy.
    """
    if type(sr) is not int or sr < 16000:
        raise ValueError("expected integer sample rate >= 16000")
    groups = {}
    for key, audio in takes:
        x = np.asarray(audio)
        if (type(key) is not int or not 21 <= key <= 108 or x.ndim != 2 or x.shape[0] != 2
                or x.shape[1] < .94*sr or x.dtype.kind != 'f' or not np.isfinite(x).all()):
            raise ValueError("expected a piano key and 940 ms of stereo floating point audio")
        values = []
        for lo, hi in ((.02, .18), (.25, .55), (.65, .94)):
            left, right = x[:, round(lo*sr):round(hi*sr)].astype(float)
            mid = (left+right)*.5
            side = (right-left)*.5
            power = np.mean(mid**2)
            if power < 1.e-14 or power < .05*np.mean(side**2):
                raise ValueError("insufficient mono signal in piano calibration")
            position = np.mean(mid*side)/power
            width = np.sqrt(np.mean((side-position*mid)**2)/power)
            values.append((position, width))
        groups.setdefault(key, []).append((np.median(np.array(values)[:, 0]), values[0][1], values[2][1]))
    if len(groups) < 3:
        raise ValueError("need three distinct piano keys")
    keys = np.array(sorted(groups))
    data = np.array([np.median(groups[k], axis=0) for k in keys])
    rows = []
    for key in keys:
        # Smooth over local resonances rather than fitting a single chord.
        nearest = np.argsort(abs(keys-key), kind='stable')[:5]
        pos, attack, tail = np.median(data[nearest], axis=0)
        # The engine blends attack towards tail with a 320 ms time constant.
        attack, tail = attack+.40*(attack-tail), tail-.13*(attack-tail)
        rows.append((int(key), *np.clip([pos, attack, tail], [-.6, 0., 0.], [.6, 1.5, 1.5]).tolist()))
    return tuple(rows)


@dataclass(frozen=True)
class KeyBalance:
    pitch: int
    velocity: float
    total_db: float
    fundamental_db: float


@dataclass(frozen=True)
class GrandChord:
    """Relative fundamental corrections for a close chord, in dB."""

    keys: tuple[int, ...]
    velocities: tuple[float, ...]
    corrections: tuple[float, ...]

    def __post_init__(self):
        if (not 2 <= len(self.keys) <= 6 or len(self.velocities) != len(self.keys)
                or len(self.corrections) != len(self.keys) or not np.isfinite(self.corrections).all()
                or any(type(k) is not int or not 21 <= k <= 108 for k in self.keys)
                or any(isinstance(v, bool) or not 0 < v <= 1 for v in self.velocities)):
            raise ValueError("expected 2–6 piano keys with velocities and finite level corrections")
        if min(np.diff(sorted(self.keys))) < 3 or max(self.keys)-min(self.keys) > 10:
            raise ValueError("need distinct fundamentals separated by 3–10 semitones")


def grand_chord(reference, synthetic, sr, keys, velocities):
    """Compare two sustained chord strikes, aligned to the first note onset.

    Use mono or channels-first stereo. The keys must sound together for
    one second. Remove overall gain independently in each analysis window.
    """
    keys, velocities = tuple(keys), tuple(velocities)
    GrandChord(keys, velocities, (0.,)*len(keys))
    if type(sr) is not int or sr < 16000:
        raise ValueError("expected an integer sample rate >= 16000")
    hz = 440.*np.exp2((np.array(keys)-69)/12.)
    n = 1 << (round(.5*sr)-1).bit_length()
    f = np.fft.rfftfreq(n, 1./sr)
    bands = [abs(f-h) < min(.081*h, max(6., .032*h)) for h in hz]

    def levels(audio):
        x = np.atleast_2d(np.asarray(audio, dtype=float))
        if x.ndim != 2 or len(x) not in (1, 2) or x.shape[1] < sr or not np.isfinite(x).all():
            raise ValueError("expected one second of finite mono or stereo piano")
        values = []
        for lo, hi in ((.05, .28), (.42, .65), (.76, .99)):
            z = x[:, round(sr*lo):round(sr*hi)]
            p = np.mean(abs(np.fft.rfft(z*np.hanning(z.shape[1]), n))**2, axis=0)
            if p.sum() < 1.e-14:
                raise ValueError("silent chord window")
            db = np.maximum(-45., 10*np.log10(1.e-12+np.array([p[b].sum() for b in bands])/p.sum()))
            values.append(db-db.mean())
        return np.array(values)

    delta = np.median(levels(reference)-levels(synthetic), axis=0)
    return GrandChord(keys, velocities, tuple(map(float, delta)))


def fit_grand_chords(source, measurements):
    """Fit a replacement voicing from relative levels, without isolated notes.

    A regularized least-squares fit shares two touch slopes across the
    keyboard. Only measured keys receive anchors. Corrections fade in over
    the first 50 ms and mostly affect the fundamental.
    """
    if not isinstance(source, Piano) or isinstance(source, VoicedPiano) or source.partial_gain_points:
        raise ValueError("expected a piano without prior voicing")
    rows = list(measurements)
    if len(rows) < 3 or not all(isinstance(m, GrandChord) for m in rows):
        raise ValueError("need at least three chord measurements")
    keys = sorted({k for m in rows for k in m.keys})
    basis = np.eye(len(keys))

    def features(key, velocity):
        position = np.clip((key-42.)/35., 0., 1.)
        touch = (velocity-.5)*5.
        return np.r_[basis[keys.index(key)], touch*(1.-position), touch*position]

    design, target = [], []
    for m in rows:
        x = np.stack([features(k, v) for k, v in zip(m.keys, m.velocities, strict=True)])
        design.extend(x-x.mean(axis=0))
        target.extend(m.corrections-np.mean(m.corrections))
    matrix = np.array(design)
    weights = np.linalg.solve(matrix.T@matrix+.2*np.eye(matrix.shape[1]), matrix.T@target)
    anchors = []
    for k in keys:
        for velocity in (.25, .5, .76):
            db = float(np.clip(features(k, velocity)@weights, -12., 12.))
            anchors.append(PianoAnchor(k, velocity, .25*db, ((0.,), (.75*db,))))
    settings = {f.name: getattr(source, f.name) for f in fields(Piano) if f.init}
    return VoicedPiano(**settings, times=(0., .05), anchors=anchors)


def _levels(audio, sr, hz):
    x = np.atleast_2d(np.asarray(audio, dtype=float))
    if x.ndim != 2 or len(x) not in (1, 2) or x.shape[1] < sr or not np.isfinite(x).all():
        raise ValueError("expected one second of finite mono or channels-first stereo piano")
    n = 1 << (round(.5*sr)-1).bit_length()
    f = np.fft.rfftfreq(n, 1./sr)
    band = abs(f-hz) < min(.081*hz, max(6., .032*hz))
    rows = []
    for lo, hi in ((.05, .28), (.42, .65), (.76, .99)):
        z = x[:, round(sr*lo):round(sr*hi)]
        power = np.mean(abs(np.fft.rfft(z*np.hanning(z.shape[1]), n))**2, axis=0)
        if power.sum() < 1.e-14:
            raise ValueError("silent analysis window")
        rows.append(10*np.log10(1.e-14+np.array([power.sum(), power[band].sum()])))
    return np.array(rows)


def key_balance(reference, synthetic, sr, pitch, velocity):
    """Measure level differences in dB. Both signals start at key-down."""
    if type(sr) is not int or sr < 16000 or type(pitch) is not int or not 21 <= pitch <= 108:
        raise ValueError("expected piano key 21..108 and sample rate >= 16000 Hz")
    if isinstance(velocity, bool) or not isinstance(velocity, (float, int)) or not 0 < velocity <= 1:
        raise ValueError("expected velocity in (0,1]")
    hz = 440.*2**((pitch-69)/12.)
    error = _levels(reference, sr, hz)-_levels(synthetic, sr, hz)
    return KeyBalance(pitch, velocity, *map(float, np.median(error, axis=0)))


def fit_grand_balance(source, measurements, *, strength=.75):
    """Fit scalar gains and a separate H1 correction for a hammer piano.

    Keep the common recording gain out of the model. Pool repeated takes
    at identical touch. Bound the total gain and preserve the original
    attack, fading into the fitted fundamental over 50 ms.
    """
    if not isinstance(source, Piano) or isinstance(source, VoicedPiano) or source.partial_gain_points:
        raise ValueError("expected a piano without prior voicing")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0 <= strength <= 1:
        raise ValueError("strength must be in [0,1]")
    groups = {}
    for m in measurements:
        if not isinstance(m, KeyBalance) or not np.isfinite([m.total_db, m.fundamental_db]).all():
            raise ValueError("expected finite key balance measurements")
        groups.setdefault((m.pitch, m.velocity), []).append((m.total_db, m.fundamental_db))
    if len({key for key, _ in groups}) < 2:
        raise ValueError("expected at least two different keys")
    errors = np.array([np.median(rows, axis=0) for rows in groups.values()])
    center = np.median(errors[:, 0])
    anchors = []
    for (key, vel), (total, fundamental) in zip(groups, errors, strict=True):
        gain = float(np.clip(total-center, -7., 7.))
        first = float(np.clip(fundamental-center-gain, -12., 8.))
        anchors.append(PianoAnchor(key, vel, gain, ((0.,), (first,))))
    settings = {f.name: getattr(source, f.name) for f in fields(Piano) if f.init}
    return VoicedPiano(**settings, times=(0., .05), anchors=anchors, voicing_amount=strength, balance_amount=strength)
