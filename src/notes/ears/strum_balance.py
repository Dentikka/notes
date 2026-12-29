"""Joint fit of string pressure and upper partials on an isolated DI brush stroke."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt


@dataclass(frozen=True)
class StrumBalance:
    """Gain offsets in fret order and a common flatwound attack control."""
    string_gain_db: tuple[float, ...]
    flatwound_bloom: float


def _align(x, sr):
    # Shift all stems together. Preserve the inter-string contact times.
    hop = round(.001*sr)
    mix = x.sum(axis=0)
    power = np.mean(mix[:len(mix)//hop*hop].reshape(-1, hop)**2, axis=1)
    if power.max() < 1.e-16:
        raise ValueError("silent stroke")
    start = hop*int(np.argmax(power > .01*power.max()))
    clip = x[:, start:start+round(.5*sr)]
    if clip.shape[1] < round(.5*sr):
        raise ValueError("need 500 ms after the attack")
    return clip/np.sqrt(power.max())


def _features(stems, sr, frequencies):
    # Per-window Gram matrices let the optimizer try new mixtures without
    # rendering, preserving phase cancellation between overlapping notes.
    high = sosfilt(butter(3, 1200, fs=sr, btype="high", output="sos"), stems)
    edges = np.rint(np.arange(26)*.02*sr).astype(int)
    blocks = []
    for band in (stems, high):
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            part = band[:, a:b]
            blocks.append(part @ part.T/(b-a))
    # Resolve relative string levels over a sustained part of the chord.
    late = stems[:, edges[10]:]
    n = late.shape[1]
    t = np.arange(n)/sr
    for f in frequencies:
        bins = f+np.arange(-6, 7, 3)
        basis = np.exp(2j*np.pi*bins[:, None]*t)*np.hanning(n)/n
        z = late @ basis.T
        blocks.append((z @ z.conj().T).real)
    return np.array(blocks)


def _levels(grams, weights):
    power = (grams @ weights) @ weights
    held = power[17:25].mean()
    if held < 1.e-12:
        raise ValueError("expected sustained chord")
    return 10*np.log10(np.maximum(power/held, 1.e-5))


def fit_strum_balance(reference, dry, bright, sr, frets):
    """Match mono DI against separated string previews with bloom at 0 and 1.

    Each preview matrix contains one row per sounding string in low-to-high
    fret order, including initial rests and the original stroke accents.
    Use the same seed and timing for both previews. This estimates relative
    levels, not the absolute input gain or the direction of the stroke.
    """
    if type(sr) is not int or not 8000 <= sr <= 192000:
        raise ValueError("invalid sample rate")
    if len(frets) != 6 or any(v is not None and (type(v) is not int or not 0 <= v <= 24) for v in frets):
        raise ValueError("expected six guitar frets or None")
    indices = [i for i, v in enumerate(frets) if v is not None]
    keys = [(40, 45, 50, 55, 59, 64)[i]+frets[i] for i in indices]
    n = len(keys)
    if n < 2 or len(set(keys)) != n:
        raise ValueError("need at least two distinct pitches and no unisons")
    freq = 440.*2**((np.array(keys)-69)/12.)
    ref, a, b = (np.asarray(x, dtype=float) for x in (reference, dry, bright))
    if (ref.ndim != 1 or a.ndim != 2 or a.shape[0] != n or a.shape != b.shape
            or min(ref.size, a.shape[1]) < round(.5*sr) or not all(np.isfinite(x).all() for x in (ref, a, b))):
        raise ValueError("expected mono DI and two matching string matrices of at least 500 ms")
    if any(np.any(np.max(abs(x), axis=1) < 1.e-9) for x in (a, b)):
        raise ValueError("silent string")
    target = _levels(_features(_align(ref[None], sr), sr, freq), np.ones(1))
    # Align using the unmodified attack. Keep the two endpoint levels linked.
    both = _align(np.vstack((a, b)), sr)
    grams = _features(both, sr, freq)

    def residual(params):
        gains = 10.**(params[:-1]/20.)
        v = params[-1]
        error = _levels(grams, np.r_[gains*(1-v), gains*v])-target
        return np.r_[error[:12], error[25:37], error[50:], .85*params[:-1]]

    result = least_squares(residual, np.r_[np.zeros(n), .5], bounds=([-6.]*n+[0.], [6.]*n+[1.]),
                           loss="soft_l1", f_scale=2., max_nfev=40)
    gains = np.zeros(6)
    gains[indices] = result.x[:-1]
    return StrumBalance(tuple(gains.tolist()), float(result.x[-1]))
