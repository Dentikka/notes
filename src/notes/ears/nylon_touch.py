"""Identify the excitation class of an isolated classical guitar stroke."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.signal import resample_poly


def _descriptor(audio, sr):
    """Fixed bandwidth and analysis clock across microphone sample rates."""
    if type(sr) is not int or not 24000 <= sr <= 192000:
        raise ValueError("nylon_touch needs an integer sample rate in 24000..192000 Hz")
    x = np.asarray(audio, dtype=float)
    if x.ndim not in (1, 2) or not x.size or (x.ndim == 2 and len(x) > 8) or not np.isfinite(x).all():
        raise ValueError("expected finite mono or channels-first audio")
    if x.ndim == 2:
        x = x.mean(0)
    if len(x) < 0.32 * sr:
        raise ValueError("need at least 320 ms of audio")
    x = x[: round(0.6 * sr)]
    # Check the local AC component before resampling or removing the
    # full-window DC offset. Neither operation may turn silence into a pick.
    if np.ptp(x[: round(0.2 * sr)]) < 1.0e-10:
        raise ValueError("no early attack")
    if sr != 48000:
        k = gcd(sr, 48000)
        x = resample_poly(x, 48000 // k, sr // k)
    x = x - np.mean(x)
    peak = np.max(abs(x))
    if peak < 1.0e-10:
        raise ValueError("silent or constant stroke")
    x = x / peak
    ms = np.mean(x[:9600].reshape(-1, 48) ** 2, axis=1)
    if ms.max() < 1.0e-7 or np.var(x[:9600]) < 1.0e-9:
        raise ValueError("no early attack")
    k = int(np.argmax(ms > 0.008 * ms.max())) * 48
    if len(x) - k < 14400:
        raise ValueError("need at least 300 ms after the attack")
    result = []
    f = np.fft.rfftfreq(16384, 1 / 48000.0)
    for start, end in ((0, 33), (40, 110), (128, 300)):
        u = x[k + 48 * start : k + 48 * end]
        p = abs(np.fft.rfft(u * np.hanning(len(u)), 16384)) ** 2
        total = np.sum(p[(f >= 65) & (f <= 10500)])
        if total < 1.0e-9:
            raise ValueError("need sustained broadband or tonal energy")
        for lo, hi in ((1000, 2500), (2500, 5400), (5400, 10500)):
            result.append(10 * np.log10(max(1.0e-7, np.sum(p[(f >= lo) & (f < hi)]) / total)))
    return np.array(result)


# Linear discriminants trained only on the calibration split of Meta Nylon
# Guitar v1.0.1 (CC0). Columns are nine log band shares, optional pitch
# and string indicators, then the intercept. Light pick is the origin.
_AUDIO = np.array(
    [
        [
            -0.20448948,
            -0.12537268,
            0.14592890,
            -0.01693893,
            -0.07480388,
            0.03888923,
            -0.12858938,
            -0.10044690,
            0.07637453,
            -4.81544943,
        ],
        [
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
        ],
        [
            -0.12464630,
            0.06087952,
            0.27720488,
            -0.09772773,
            -0.07028996,
            0.05292441,
            0.08330778,
            -0.05741811,
            -0.01624772,
            4.69563975,
        ],
    ]
)
_POSITION = np.array(
    [
        [
            -0.21081964,
            -0.17421856,
            0.07251456,
            -0.06157521,
            -0.10210425,
            0.01795985,
            -0.16833729,
            -0.06671220,
            0.08706750,
            1.59096701,
            0.19988256,
            2.06719399,
            0.06335902,
            -1.32368250,
            0.47851773,
            -1.39132978,
            -10.95204654,
        ],
        [
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
            0.00000000,
        ],
        [
            -0.14481466,
            0.04575111,
            0.37696391,
            -0.09893950,
            -0.02618565,
            0.21203172,
            0.06941317,
            -0.03041002,
            0.08417063,
            -1.92929585,
            -6.17424260,
            -0.87669527,
            3.66541439,
            -0.86683458,
            1.13019131,
            3.34522399,
            19.71064843,
        ],
    ]
)
for _weights in (_AUDIO, _POSITION):
    _weights.flags.writeable = False


@dataclass(frozen=True)
class NylonTouch:
    """Nearest calibration layer and score gap to the second choice.

    The gap is a linear discriminant margin, not a probability.
    Velocity is the synthesis anchor associated with the selected layer.
    """

    technique: str
    velocity: float
    margin: float
    bands_db: tuple[float, ...]

    def params(self):
        return {"technique": self.technique}


def nylon_touch(audio, sr, *, pitch=None, string=None):
    """Estimate finger, light pick or firm pick on an isolated nylon note.

    Supply both MIDI pitch and string (1 high E through 6 low E) to
    compensate for register, or omit both for an audio-only estimate.
    Capture the attack within the first 200 ms. The estimator needs at
    least 300 ms after it. Avoid using on chords, mixtures, heavily EQ'd
    recordings or strokes without a clear attack.
    """
    features = _descriptor(audio, sr)
    if pitch is None and string is None:
        score = _AUDIO @ np.r_[features, 1.0]
    else:
        if type(string) is not int or not 1 <= string <= 6:
            raise ValueError("use both pitch and string in 1..6")
        from notes.engine.coil import OPEN

        if (
            not isinstance(pitch, (int, float, np.integer, np.floating))
            or not OPEN[string - 1] <= pitch <= OPEN[string - 1] + 24
        ):
            raise ValueError("use a playable MIDI pitch and string together")
        score = _POSITION @ np.r_[features, (pitch - 60.0) / 12.0, np.eye(6)[string - 1], 1.0]
    order = np.argsort(score)
    layer = order[-1]
    return NylonTouch(
        "finger" if layer == 0 else "pick",
        0.9 if layer == 2 else 0.6,
        float(score[layer] - score[order[-2]]),
        tuple(map(float, features)),
    )
