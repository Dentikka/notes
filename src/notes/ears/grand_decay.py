"""Calibrate a grand piano's late fundamental loss from isolated strikes."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import resample_poly

from notes.engine.base import RenderContext, Voice
from notes.engine.instruments.orchestral import Piano

_SR = 48000
_CENTERS = np.array([0.15, 0.55, 0.80, 1.05, 1.30])


def fit_ring_balance(pitches, recorded_db, rendered_db) -> tuple[float, ...]:
    """Estimate Piano.ring_balance from aligned, one-second triad exercises.

    Pass one mean MIDI pitch per chord, and two N by 6 arrays of RMS dB
    levels measured relative to onset in windows (ms) [-330,-70], [75,250],
    [350,550], [550,750], [780,970], [1040,1140]. Match pedal and key
    timings, and render with ring_balance disabled. Each take has its own
    level reference. Distant mics can reach the room floor before release.
    """
    pitch = np.asarray(pitches, dtype=float)
    ref, syn = (np.asarray(z, dtype=float) for z in (recorded_db, rendered_db))
    if (pitch.ndim != 1 or not pitch.size or not np.all((pitch >= 21) & (pitch <= 108))
            or ref.shape != (pitch.size, 6) or syn.shape != ref.shape
            or not np.isfinite(ref).all() or not np.isfinite(syn).all()):
        raise ValueError("expected piano pitches and two finite N by 6 level matrices")
    valid = (ref[:, 2:] - ref[:, :1] > 10) & (ref[:, 1:2] - ref[:, :1] > 10)
    if not valid.any():
        raise ValueError("no measurements above the noise floor")
    keys = np.arange(24, 109, 12)
    weights = np.array([np.interp(pitch, keys, col) for col in np.eye(len(keys))]).T
    elapsed = np.array([.45, .65, .875, 1.09]) - .1625
    design = (weights[:, None, :] * elapsed[None, :, None])[valid]
    target = ((ref[:, 2:] - ref[:, 1:2]) - (syn[:, 2:] - syn[:, 1:2]))[valid]
    # Shrink unsupported rates towards zero and discourage octave jumps.
    fit = least_squares(lambda r: np.r_[design @ r - target, r, np.diff(r)], np.zeros(len(keys)),
                        loss="soft_l1", f_scale=2, bounds=(-6, 6))
    return tuple(map(float, fit.x.round(3)))


@dataclass(frozen=True)
class GrandStrike:
    """One held note with up to 100 ms of silence before the attack.

    Supply mono or channels-first stereo floating point audio. Keep the
    key down for at least 1.4 seconds without pedal or other notes.
    """

    audio: np.ndarray
    rate: int
    pitch: int
    velocity: float


@dataclass(frozen=True)
class GrandDecayFit:
    fundamental_loss: tuple[float, float]
    used: tuple[int, int]
    rejected: int


def _trace(x, key):
    if x.shape[1] < round(1.385 * _SR):
        raise ValueError("need a held note for at least 1.385 seconds after onset")
    early = x[:, :14400].reshape(len(x), -1, 48)
    level = np.mean(early**2, axis=(0, 2))
    if not level.max() > 0:
        raise ValueError("silent piano attack")
    start = 48 * int(np.argmax(level > level.max() * 0.055**2))
    if x.shape[1] - start < round(1.385 * _SR):
        raise ValueError("insufficient audio after piano onset")
    centers = np.rint(_CENTERS * _SR).astype(int) + start
    frames = x[:, centers[:, None] + np.arange(-4080, 4080)]
    p = np.mean(abs(np.fft.rfft(frames * np.hanning(8160), 16384, axis=-1)) ** 2, axis=0)
    grid = np.fft.rfftfreq(16384, 1 / _SR)
    f0 = 440 * 2 ** ((key - 69) / 12)
    candidates = np.flatnonzero(abs(grid - f0) < 0.05 * f0 + 12)
    peak = grid[candidates[np.argmax(p[0, candidates])]]
    width = min(0.075 * f0 + 6.0, 0.012 * peak + 16.0)
    distance = abs(grid - peak)
    signal = p[:, distance < width].sum(1)
    side = p[:, (distance > width * 1.6) & (distance < width * 2.6)].sum(1)
    valid = (signal > 10 * side) & (signal > signal[0] * 10 ** (-5.5))
    return 10 * np.log10(np.maximum(signal, 1.0e-30)), valid


def fit_grand_decay(source: Piano, strikes: Iterable[GrandStrike]) -> GrandDecayFit:
    """Return bounded rates for dataclasses.replace(source, fundamental_loss=...).

    Compare each strike to a synthesis at the same velocity. Reject windows
    with less than 10 dB contrast over the local noise floor or more than
    55 dB of decay. Each accepted strike contributes one median slope.
    Shrink adjustments by 20 percent. Registers with fewer than two
    distinct supported keys retain their original settings.
    """
    if not isinstance(source, Piano) or source.register_model not in ("balanced", "grand"):
        raise ValueError("expected grand or balanced piano")
    slopes = [[], []]
    keys = [set(), set()]
    rejected = 0
    ctx = RenderContext(_SR, 100.0)
    for strike in strikes:
        k, v = strike.pitch, strike.velocity
        if not isinstance(k, (int, np.integer)) or not 60 <= k <= 108:
            raise ValueError("expected MIDI key 60 to 108")
        if isinstance(v, bool) or not isinstance(v, (float, int, np.floating)) or not 0 < v <= 1:
            raise ValueError("velocity must be in (0,1]")
        if not isinstance(strike.rate, (int, np.integer)) or not 16000 <= strike.rate <= 192000:
            raise ValueError("invalid recording rate")
        x = np.atleast_2d(strike.audio)
        if x.ndim != 2 or len(x) not in (1, 2) or not x.size or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError("expected finite mono or stereo floating point audio")
        x = resample_poly(x.astype(float), _SR, int(strike.rate), axis=1)
        target, ok = _trace(x, k)
        if not ok[0] or ok[1:].sum() < 2:
            rejected += 1
            continue
        note = Voice(440 * 2 ** ((int(k) - 69) / 12), int(k), 1.5, float(v), {})
        y = source.voice(note, ctx, np.random.default_rng(42))
        model, supported = _trace(y[None], k)
        use = ok[1:] & supported[1:]
        if not supported[0] or use.sum() < 2:
            rejected += 1
            continue
        delta = (model[1:] - model[0]) - (target[1:] - target[0])
        region = int(k >= 90)
        slopes[region].append(float(np.median((delta / (_CENTERS[1:] - _CENTERS[0]))[use])))
        keys[region].add(int(k))
    if not any(slopes):
        raise ValueError("no strikes with a measurable fundamental")
    rates = list(source.fundamental_loss)
    for i, group in enumerate(slopes):
        if len(keys[i]) >= 2:
            rates[i] = float(np.clip(rates[i] + 0.8 * np.median(group) * source.sustain / 8.0, -10.0, 10.0))
    return GrandDecayFit((rates[0], rates[1]), (len(slopes[0]), len(slopes[1])), rejected)
