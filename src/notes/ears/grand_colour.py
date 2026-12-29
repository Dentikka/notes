"""Brightness calibration from paired single notes, independent of recording gain."""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import resample_poly

from notes.ears.grand_decay import GrandStrike
from notes.engine import RenderContext, Voice
from notes.engine.grand import COLOUR_KEYS, COLOUR_TOUCH
from notes.engine.instruments.orchestral import Piano


def voice_grand_colour(source: Piano, strikes: Iterable[GrandStrike]) -> Piano:
    """Return a new piano calibrated to isolated notes, replacing any previous colour profile."""
    if not isinstance(source, Piano) or source.register_model not in ("balanced", "grand"):
        raise ValueError("expected grand or balanced piano")
    piano = replace(source, colour_profile=())
    ctx = RenderContext(48000, 100.)
    keys, velocities, reference, rendered = [], [], [], []
    for strike in strikes:
        k, v, rate = strike.pitch, strike.velocity, strike.rate
        if not isinstance(k, (int, np.integer)) or not 21 <= k < 75:
            raise ValueError("expected MIDI key 21..74")
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating)) or not 0 < v <= 1:
            raise ValueError("expected velocity in (0,1]")
        if not isinstance(rate, (int, np.integer)) or not 16000 <= rate <= 192000:
            raise ValueError("invalid recording rate")
        x = np.asarray(strike.audio, dtype=float)
        if x.ndim not in (1, 2) or not x.size or (x.ndim == 2 and len(x) not in (1, 2)):
            raise ValueError("expected mono or stereo recording")
        reference.append(grand_bands(resample_poly(x, ctx.sr, int(rate), axis=-1), ctx.sr))
        note = Voice(440*2**((int(k)-69)/12), int(k), 1.1, float(v), {})
        rendered.append(grand_bands(piano.voice(note, ctx, np.random.default_rng(42)), ctx.sr))
        keys.append(k)
        velocities.append(v)
    return replace(piano, colour_profile=fit_grand_colour(keys, velocities, reference, rendered))


def grand_bands(audio, sr):
    """Mean relative dB in octave bands 1–2, 2–4 and 4–8 kHz.

    Provide mono or channels-first audio with a single held note, at most
    200 ms of leading silence, and at least 500 ms after onset.
    """
    x = np.asarray(audio, dtype=float)
    if (type(sr) is not int or not 16000 <= sr <= 192000 or x.ndim not in (1, 2)
            or x.shape[-1] < sr*.5 or not np.isfinite(x).all()):
        raise ValueError("expected finite held piano audio at 16–192 kHz")
    x = np.atleast_2d(x)
    if not 1 <= len(x) <= 2:
        raise ValueError("expected mono or stereo")
    hop = round(.001*sr)
    levels = np.mean(x[:, :300*hop].reshape(len(x), 300, hop)**2, axis=(0, 2))
    if levels.max() < 1.e-16:
        raise ValueError("silent note")
    start = hop*int(np.argmax(levels > .055**2*levels.max()))
    edges = np.rint(sr*np.array([.025, .075, .16, .30, .50])).astype(int)+start
    if edges[-1] > x.shape[-1]:
        raise ValueError("need 500 ms after onset")
    values = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        size = 1 << int(b-a-1).bit_length()
        f = np.fft.rfftfreq(size, 1/sr)
        p = np.mean(abs(np.fft.rfft(x[:, a:b]*np.hanning(b-a), size))**2, axis=0)
        if p.sum() <= 1.e-16:
            raise ValueError("expected sustained note")
        bands = [p[(f >= lo) & (f < 2*lo)].sum()/p.sum() for lo in (1000, 2000, 4000)]
        values.append(10*np.log10(np.maximum(bands, 1.e-6)))
    return np.mean(values, axis=0)


def fit_grand_colour(keys, velocities, recorded_db, rendered_db):
    """Fit Piano.colour_profile to paired grand_bands measurements below MIDI 75.

    Measure the same pitches and touches with all other piano settings fixed.
    Supply one row per strike. The 30 resulting rows are ordered by key,
    then velocity. Unsupported regions shrink toward the original tone.
    """
    k, v, ref, syn = (np.asarray(x, dtype=float) for x in (keys, velocities, recorded_db, rendered_db))
    if (k.ndim != 1 or len(np.unique(k)) < 3 or v.shape != k.shape or ref.shape != (len(k), 3)
            or syn.shape != ref.shape or not np.all((k >= 21) & (k < 75) & (k == np.floor(k)))
            or not np.all((v > 0) & (v <= 1)) or not np.isfinite(ref).all() or not np.isfinite(syn).all()):
        raise ValueError("expected three distinct keys in 21..74, velocities and two N by 3 level matrices")

    def weights(axis, x):
        return np.stack([np.interp(x, axis, row) for row in np.eye(len(axis))], axis=1)

    design = (weights(COLOUR_KEYS, k)[:, :, None]*weights(COLOUR_TOUCH, v)[:, None, :]).reshape(len(k), -1)
    target = np.clip(ref-syn, -15., 15.)

    def residual(x, goal):
        table = x.reshape(len(COLOUR_KEYS), len(COLOUR_TOUCH))
        return np.r_[design @ x-goal, .56*x, .45*np.diff(table, axis=0).ravel(), .28*np.diff(table, axis=1).ravel()]

    fits = []
    for goal in target.T:
        fit = least_squares(residual, np.zeros(design.shape[1]), args=(goal,), bounds=(-10., 10.),
                            loss="soft_l1", f_scale=4.)
        fits.append(fit.x)
    return tuple(tuple(row) for row in np.stack(fits, axis=1).tolist())
