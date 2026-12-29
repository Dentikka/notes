"""Identify the sweep direction and contacts of one isolated guitar chord."""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class StringOnsets:
    """Relative times in playing order. Margin is a score difference, not a probability."""

    direction: str
    contacts_ms: tuple[tuple[int, int], ...]
    margin: float

    def options(self, bpm, *, min_margin=0.):
        """Pass these two keywords to strum with the original fingering."""
        if not np.isfinite(min_margin) or min_margin < 0:
            raise ValueError("expected nonnegative margin")
        if self.margin < min_margin:
            raise ValueError("ambiguous strum direction")
        if not np.isfinite(bpm) or bpm <= 0:
            raise ValueError("expected positive tempo")
        offsets = tuple(Fraction(t)*Fraction(str(bpm))/60000 for _, t in self.contacts_ms)
        return dict(direction=self.direction, contact_offsets=offsets)


def _path(scores):
    """Choose one ordered sequence on the 2 ms grid by dynamic programming."""
    axis = np.arange(scores.shape[1])
    gap = axis[:, None]-axis
    transitions = np.where((gap >= 3) & (gap <= 82), -.0015*abs(gap-23), -np.inf)
    # First contact is near the initial energy crossing, with 35 ms of padding.
    best = scores[0]-.05*np.maximum(0, abs(axis-17)-5)
    parents = []
    for row in scores[1:]:
        options = best[None, :]+transitions
        parents.append(options.argmax(axis=1))
        best = row+options.max(axis=1)
    times = [int(best.argmax())]
    for parent in reversed(parents):
        times.append(int(parent[times[-1]]))
    return float(best.max()), np.array(times[::-1])*2


def detect_strum(audio, sr, frets):
    """Infer a single monotone stroke from clean mono audio and known frets.

    Use three or more distinct pitches, low string first. Allow up to 200 ms
    leading silence and keep 450 ms after the onset. Intended for separated
    contacts 6–164 ms apart within a 330 ms sweep. The output is relative to
    first contact, not a transcription of the chord or of absolute timing.
    """
    if len(frets) != 6 or any(v is not None and (type(v) is not int or not 0 <= v <= 24) for v in frets):
        raise ValueError("expected six guitar frets or None")
    wires = [6-i for i, v in enumerate(frets) if v is not None]
    keys = [k+v for k, v in zip((40, 45, 50, 55, 59, 64), frets, strict=True) if v is not None]
    if len(keys) < 3 or len(set(keys)) != len(keys):
        raise ValueError("need at least three distinct pitches and no unisons")
    x = np.asarray(audio, dtype=float)
    if type(sr) is not int or not 8000 <= sr <= 192000 or x.ndim != 1 or len(x) < .45*sr or not np.isfinite(x).all():
        raise ValueError("expected finite mono guitar audio")
    peak = np.max(abs(x))
    if peak < 1.e-10:
        raise ValueError("silent stroke")
    y = resample_poly(x[:sr]/peak, 8000, sr)
    power = np.mean(y[:len(y)//8*8].reshape(-1, 8)**2, axis=1)
    first = int(np.argmax(power > power.max()*.01))
    if power.max() < 1.e-14 or first > 200 or len(power)-first < 450:
        raise ValueError("missing or incomplete stroke")
    y = np.pad(y, (280, 400))[first*8:(first+480)*8]
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 160), 320)[::16]
    power = abs(np.fft.rfft(frames*np.hanning(320), 512))**2
    bins = np.fft.rfftfreq(512, 1/8000)
    hz = 440.*np.exp2((np.array(keys)-69)/12.)
    scores = []
    for j, fundamental in enumerate(hz):
        others = np.delete(hz, j)[:, None]*np.arange(1, 21)
        parts, weights = [], []
        for n in range(1, 11):
            center = n*fundamental
            if center > 3400:
                break
            radius = max(18., center*.02)
            distance = np.min(abs(center-others))
            if distance < radius*1.35:
                continue
            parts.append(power[:, abs(bins-center) < radius].sum(axis=1))
            weights.append(min(distance/(radius*3), 1.))
        if not parts:
            parts = [power[:, abs(bins-fundamental) < 20].sum(axis=1)]
            weights = [1.]
        bands = np.asarray(parts)
        scale = np.maximum(np.percentile(bands, 90, axis=1, keepdims=True), max(1.e-15, .002*bands.max()))
        amp = np.average(np.sqrt((bands/scale).clip(0, 4)), axis=0, weights=weights)
        before = np.r_[np.zeros(6), amp[:-6]]
        after = np.r_[amp[6:], amp[-6:]]
        later = np.r_[amp[17:], amp[-17:]]
        # Favor energy that persists after the broadband pick click.
        scores.append((after-before)/(after+before+.3)+.85*(np.minimum(later, after)-before))
    matrix = np.array(scores)[:, :185]
    down, times = _path(matrix)
    up, reverse = _path(matrix[::-1])
    if up > down:
        times = reverse
        wires.reverse()
    contacts = tuple((w, int(t-times[0])) for w, t in zip(wires, times, strict=True))
    return StringOnsets("up" if up > down else "down", contacts, abs(up-down)/len(wires))
