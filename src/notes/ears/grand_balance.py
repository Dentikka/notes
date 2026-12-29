"""Key balance from isolated piano strikes at a common recording gain."""
from dataclasses import dataclass, fields

import numpy as np

from notes.engine.instruments.orchestral import Piano
from notes.engine.instruments.voiced_piano import PianoAnchor, VoicedPiano


@dataclass(frozen=True)
class KeyBalance:
    pitch: int
    velocity: float
    total_db: float
    fundamental_db: float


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
