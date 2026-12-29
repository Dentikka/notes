"""Direction of isolated acoustic strums from relative band energies."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

_BANDS = (55, 180, 310, 520, 900, 1500, 2500, 4200, 6800, 10000)
_WINDOWS = (0, 1, 2, 3, 4, 6, 9, 14, 22, 38, 80)
_SIZE = 2*(len(_BANDS)-1)*(len(_WINDOWS)-1)


def _features(audio, sr):
    x = np.atleast_2d(np.asarray(audio, dtype=float))
    if type(sr) is not int or not 22050 <= sr <= 192000:
        raise ValueError("expected 22050 to 192000 Hz")
    if x.ndim != 2 or len(x) not in (1, 2) or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite mono or stereo audio")
    peak = np.max(abs(x))
    if peak < 1.e-10 or x.shape[-1] < .46*sr:
        raise ValueError("silent or short stroke")
    y = resample_poly(x/peak, 24000, sr, axis=-1)
    # Locate the attack on a common stereo clock, without summing polarities.
    ms = y[:, :y.shape[1]//24*24].reshape(len(y), -1, 24)
    power = np.convolve(np.mean(ms**2, axis=(0, 2)), np.ones(6)/6, "same")
    start = int(np.argmax(power > power.max()*.01))*24
    if y.shape[1]-start < 11040:
        raise ValueError("need 460 ms after the attack")
    clip = np.pad(y[:, max(0, start-480):start+11040], ((0, 0), (max(0, 480-start), 0)))
    frames = np.lib.stride_tricks.sliding_window_view(clip, 960, axis=1)[:, ::120]
    spectrum = np.mean(abs(np.fft.rfft(frames*np.hanning(960), 2048))**2, axis=0)
    bins = np.searchsorted(np.fft.rfftfreq(2048, 1/24000), _BANDS)
    bands = np.add.reduceat(spectrum, bins, axis=1)[:, :-1]
    energy = np.stack([bands[i:j].mean(axis=0) for i, j in zip(_WINDOWS[:-1], _WINDOWS[1:], strict=True)])
    total = energy.sum(axis=1, keepdims=True)
    if total.max() < 1.e-10:
        raise ValueError("no usable attack energy")
    level = 10*np.log10(1.e-5+energy/total.max())
    colour = 10*np.log10(1.e-5+energy/total.clip(1.e-12))
    return np.vstack([level-level[-1], colour]).ravel()


@dataclass(frozen=True)
class StrumDirection:
    """Linear direction model. Positive scores favor downstrokes."""

    weights: tuple[float, ...]
    bias: float

    def __post_init__(self):
        a = np.asarray(self.weights, dtype=float)
        if a.shape != (_SIZE,) or not np.isfinite(a).all() or not np.isfinite(self.bias):
            raise ValueError("invalid strum direction model")
        object.__setattr__(self, "weights", tuple(map(float, a)))

    def score(self, audio, sr):
        """Signed projection, not a probability. Supply a single isolated hit."""
        return float(_features(audio, sr) @ self.weights+self.bias)

    def predict(self, audio, sr, *, min_margin=0.):
        """Return up, down, or None for an ambiguous stroke. No fingering required."""
        if not np.isfinite(min_margin) or min_margin < 0:
            raise ValueError("expected nonnegative margin")
        score = self.score(audio, sr)
        if abs(score) <= min_margin:
            return None
        return "down" if score > 0 else "up"


def fit_strum_direction(takes, sr):
    """Fit from (direction, audio) pairs. Keep chord roots separate for validation.

    Use at least three examples per direction, preferably from the same
    guitar and microphone, spanning similar grips and speeds on both sides.
    Only regression coefficients are retained.
    """
    groups = {"down": [], "up": []}
    for direction, audio in takes:
        if direction not in groups:
            raise ValueError("expected down or up")
        groups[direction].append(_features(audio, sr))
    if min(map(len, groups.values())) < 3:
        raise ValueError("need three strokes per direction")
    x = np.vstack([*groups["down"], *groups["up"]])
    y = np.repeat([1., -1.], [len(g) for g in groups.values()])
    # Equal contribution from each direction despite unequal take counts.
    w = np.repeat([.5/len(g) for g in groups.values()], [len(g) for g in groups.values()])
    center = w @ x
    scale = np.sqrt(w @ (x-center)**2).clip(.1)
    z = (x-center)/scale
    coeff = np.linalg.solve((z.T*w) @ z+.1*np.eye(_SIZE), z.T @ (w*y))/scale
    return StrumDirection(tuple(coeff), -float(center @ coeff))
