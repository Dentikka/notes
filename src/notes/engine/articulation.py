"""Expressive pitch: vibrato, bends and slides, read from per-note parameters.

Parameters (all optional; set them with ``Music.vibrato/bend/slide`` or the melody
notation ``~`` and ``^n``):

    vibrato  depth in semitones (peak)          vibrato_rate Hz (5.5)   vibrato_delay s (0.2)
    bend     semitones the bend reaches         bend_start s (0.0)      bend_time s (0.15)
    slide    semitones away the note glides in from at its onset        slide_time s (0.08)
    pitch_points  [(seconds from onset, semitone offset), ...], linearly interpolated
    vibrato_pulses  [(start, crest, end, depth), ...], times in seconds and
                    upward excursion in semitones, replacing periodic vibrato

`vibrato_shape` chooses how the pitch moves: 'sine' swings evenly around the note (voice,
violin, synth); 'push' only ever raises it, the way a guitarist's finger pushes the string
across the fret and lets it back, with the same peak-to-peak swing and a rate that wanders
by a few per cent (given an `rng`).

Instruments with oscillators turn the curve into a frequency track. Strings are rendered
at a fixed pitch and read back at a varying rate, which moves the string's harmonics with
the pitch — what bending a real string does — while the amp and cabinet after it stay put.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

__all__ = ["expression_curve", "pitch_curve", "variable_rate_read"]

_VIBRATO_FADE_S = 0.3
_RATE_WANDER = 0.08


def _string_group(string: object) -> str | None:
    """Only explicit assignments can silence an already ringing guitar string."""
    if string is None:
        return None
    if type(string) is not int or not 1 <= string <= 6:
        raise ValueError("string must be an integer from 1 to 6")
    return f"string-{string}"


def _partial_gains(value: object, *, name: str = 'partial_gains') -> tuple[float, ...]:
    """Bounded static modal gains shared by readout and force controls."""
    if not isinstance(value, (tuple, list)) or len(value) > 80:
        raise ValueError(f'{name} needs at most 80 gains in [0, 16]')
    try:
        gains = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} needs finite gains in [0, 16]') from error
    if gains.ndim != 1 or not np.isfinite(gains).all() or np.any(gains < 0) or np.any(gains > 16):
        raise ValueError(f'{name} needs finite gains in [0, 16]')
    return tuple(float(x) for x in gains)


def _partial_t60s(value: object) -> tuple[float | None, ...]:
    """Optional positive loss times for individual mechanical string coordinates."""
    if not isinstance(value, (tuple, list)) or len(value) > 80:
        raise ValueError('partial_t60s needs at most 80 positive seconds or None entries')
    result: list[float | None] = []
    for item in value:
        if item is None:
            result.append(None)
            continue
        try:
            seconds = float(item)
        except (ValueError, TypeError) as error:
            raise ValueError('partial_t60s needs finite positive seconds or None') from error
        if isinstance(item, (bool, np.bool_)) or not np.isfinite(seconds) or seconds <= 0:
            raise ValueError('partial_t60s needs finite positive seconds or None')
        with np.errstate(over='ignore', divide='ignore'):
            if not np.isfinite(np.log(1000)/seconds):
                raise ValueError('partial_t60s produces a nonfinite damping rate')
        result.append(seconds)
    return tuple(result)


def _partial_t60_steps(value: object) -> tuple[tuple[float, tuple[float | None, ...]], ...]:
    """Onset-relative replacement schedules for positive mechanical loss times."""
    if not isinstance(value, (tuple, list)) or len(value) > 64:
        raise ValueError('partial_t60_steps needs at most 64 (seconds, losses) rows')
    result: list[tuple[float, tuple[float | None, ...]]] = []
    for row in value:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ValueError('partial_t60_steps rows must contain seconds and a loss tuple')
        try:
            time = float(row[0])
        except (TypeError, ValueError) as error:
            raise ValueError('partial_t60_steps needs increasing nonnegative finite seconds') from error
        if (isinstance(row[0], (bool, np.bool_)) or not np.isfinite(time) or time < 0
                or (result and time <= result[-1][0])):
            raise ValueError('partial_t60_steps needs increasing nonnegative finite seconds')
        result.append((time, _partial_t60s(row[1])))
    return tuple(result)


def _partial_gain_points(value: object, *, name: str = 'partial_gain_points') -> tuple[tuple[float, ...], ...]:
    """Rows of seconds and linear mode gains; shared by harmonic/modal readouts."""
    if not isinstance(value, (tuple, list)) or len(value) > 512:
        raise ValueError(f'{name} needs at most 512 time/gain rows')
    if not value:
        return ()
    try:
        points = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} needs rectangular finite time/gain rows') from error
    if (points.ndim != 2 or not 2 <= points.shape[1] <= 81 or not np.isfinite(points).all()
            or points[0, 0] < 0 or np.any(np.diff(points[:, 0]) <= 0)
            or np.any(points[:, 1:] < 0) or np.any(points[:, 1:] > 16)):
        raise ValueError(f'{name} needs increasing nonnegative seconds and 1..80 gains in [0, 16]')
    return tuple(tuple(float(x) for x in row) for row in points)


def _unison_strings(value: object) -> int | None:
    if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value not in (1, 2, 3)):
        raise ValueError('unison_strings must be None or an integer from 1 to 3')
    return value


def expression_curve(params: Mapping[str, Any], n: int, sr: int) -> np.ndarray | None:
    """Optional audio gain curve: (seconds from onset, linear gain in [0, 1]).

    Values interpolate linearly and hold outside the point range, including the
    note's release. This is expression gain before inserts, not a change in the
    instrument's excitation velocity or bow pressure. None preserves old renders.
    """
    points = params.get("expression_points")
    if points is None:
        return None
    if n < 0 or sr <= 0:
        raise ValueError("expression needs a nonnegative sample count and positive rate")
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 1
            or not np.isfinite(points).all() or points[0, 0] < 0 or np.any(np.diff(points[:, 0]) <= 0)
            or np.any(points[:, 1] < 0) or np.any(points[:, 1] > 1)):
        raise ValueError("expression_points need increasing nonnegative seconds and finite gains from 0 to 1")
    return np.interp(np.arange(n)/sr, points[:, 0], points[:, 1])


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _vibrato_phase(rate: float, t: np.ndarray, sr: int, rng: np.random.Generator | None) -> np.ndarray:
    """Phase (radians) of a vibrato starting at t = 0, its rate wandering slowly given an rng."""
    inst = np.full(t.shape, rate)
    if rng is not None:
        slow = sum(np.sin(2.0 * np.pi * f * t + rng.uniform(0.0, 2.0 * np.pi)) for f in (0.37, 0.83))
        inst *= 1.0 + 0.5 * _RATE_WANDER * slow
    inst[t <= 0.0] = 0.0
    return 2.0 * np.pi * np.cumsum(inst) / sr


def _finger_pulses(rows, time):
    """Successive lateral string pushes with zero slope at each reversal."""
    if not isinstance(rows, (tuple, list)) or not 1 <= len(rows) <= 256:
        raise ValueError("vibrato_pulses needs 1..256 gestures")
    curve = np.zeros_like(time)
    last = 0.
    for row in rows:
        if (not isinstance(row, (tuple, list)) or len(row) != 4
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (float, int, np.floating, np.integer))
                       or not np.isfinite(v) for v in row)):
            raise ValueError("vibrato_pulses expects start, crest, end and semitones")
        start, crest, end, depth = row
        if not (last <= start < crest < end and 0 <= depth <= 3.):
            raise ValueError("vibrato_pulses needs ordered, non-overlapping gestures and depth in [0,3]")
        i, j = np.searchsorted(time, (start, end))
        t = time[i:j]
        curve[i:j] = depth*_smoothstep(np.minimum((t-start)/(crest-start), (end-t)/(end-crest)))
        last = end
    return curve


def pitch_curve(
    params: Mapping[str, Any],
    n: int,
    sr: int,
    *,
    vibrato_shape: str = "sine",
    rng: np.random.Generator | None = None,
) -> np.ndarray | None:
    """Pitch offset in semitones for each of the `n` samples of a voice; None for a plain note."""
    vibrato = float(params.get("vibrato", 0.0))
    bend = float(params.get("bend", 0.0))
    slide = float(params.get("slide", 0.0))
    points = params.get("pitch_points")
    pulses = params.get("vibrato_pulses")
    if not (vibrato or bend or slide) and points is None and pulses is None:
        return None
    t = np.arange(n) / sr
    curve = np.zeros(n)
    if points is not None:
        points = np.asarray(points, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 1
                or not np.isfinite(points).all() or points[0, 0] < 0 or np.any(np.diff(points[:, 0]) <= 0)):
            raise ValueError("pitch_points must be finite (nonnegative increasing seconds, semitones) pairs")
        curve += np.interp(t, points[:, 0], points[:, 1])
    if slide:
        curve += slide * (1.0 - _smoothstep(t / max(float(params.get("slide_time", 0.08)), 1e-3)))
    if bend:
        start, time = float(params.get("bend_start", 0.0)), max(float(params.get("bend_time", 0.15)), 1e-3)
        curve += bend * _smoothstep((t - start) / time)
    if pulses is not None:
        curve += _finger_pulses(pulses, t)
        if vibrato and vibrato_shape == "push" and rng is not None:
            # Replacing the default motion must not change the pick noise.
            rng.uniform(-np.pi, np.pi, 2)
    elif vibrato:
        delay, rate = float(params.get("vibrato_delay", 0.2)), float(params.get("vibrato_rate", 5.5))
        fade = np.clip((t - delay) / _VIBRATO_FADE_S, 0.0, 1.0)
        if vibrato_shape == "push":
            phase = _vibrato_phase(rate, t - delay, sr, rng)
            curve += vibrato * fade * (1.0 - np.cos(phase))
        elif vibrato_shape == "sine":
            curve += vibrato * fade * np.sin(2.0 * np.pi * rate * (t - delay))
        else:
            raise ValueError(f"vibrato_shape must be 'sine' or 'push', got {vibrato_shape!r}")
    return curve


def variable_rate_read(render: Callable[[int], np.ndarray], curve: np.ndarray, *,
                       interpolation: str = "linear") -> np.ndarray:
    """Play a fixed-pitch signal back at a varying rate so its pitch follows `curve` (semitones).

    `render(m)` must return m samples of the source; it is asked for exactly as many as the
    readout consumes, plus filter lookahead in sinc mode. The original linear
    interpolation remains the default. Optional sinc interpolation suppresses
    fractional-sample coloration and applies a rate-dependent anti-alias filter.
    Its upward rate is limited to 16x (four octaves) to bound the filter support.
    """
    if interpolation not in ("linear", "sinc"):
        raise ValueError("pitch interpolation must be linear or sinc")
    curve = np.asarray(curve, dtype=float)
    if curve.ndim != 1 or not np.isfinite(curve).all():
        raise ValueError("pitch curve must be a finite one-dimensional array")
    if not len(curve):
        return np.zeros(0)
    ratio = 2.0 ** (curve / 12.0)
    if not np.isfinite(ratio).all() or np.any(ratio <= 0):
        raise ValueError("pitch curve produces an invalid playback rate")
    position = np.concatenate(([0.0], np.cumsum(ratio[:-1])))
    if interpolation == "sinc" and np.any(curve):
        if ratio.max() > 16:
            raise ValueError("sinc pitch interpolation supports at most four octaves upward")
        return _sinc_read(render, position, ratio)
    source = render(int(np.ceil(position[-1])) + 2)
    return np.interp(position, np.arange(source.size), source)


def _sinc_read(render: Callable[[int], np.ndarray], position: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """Blackman-windowed sinc, 16 zero crossings on either side at the local rate.

    Positions remain centered on the requested times: filter lookahead introduces
    no extra event delay. Samples before the source begins are zero. Chunking
    bounds temporary arrays independently of the note length.
    """
    cutoff = np.minimum(1.0, 1.0/ratio)
    radius = int(np.ceil(16.0/cutoff.min()))
    count = int(np.ceil(position[-1])) + radius + 1
    source = np.asarray(render(count), dtype=float)
    if source.shape != (count,) or not np.isfinite(source).all():
        raise ValueError("pitch source must return the requested number of finite mono samples")
    offsets = np.arange(-radius+1, radius+1)
    output = np.empty(len(position))
    for start in range(0, len(position), 4096):
        stop = min(len(position), start+4096)
        at = position[start:stop, None]
        indices = np.floor(at).astype(np.int64) + offsets
        distance = (at-indices) * cutoff[start:stop, None]
        inside = abs(distance) < 16
        window = .42 + .5*np.cos(np.pi*distance/16) + .08*np.cos(2*np.pi*distance/16)
        weights = np.sinc(distance) * window * inside
        weights /= weights.sum(axis=1, keepdims=True)
        values = source[np.clip(indices, 0, count-1)] * (indices >= 0)
        output[start:stop] = np.sum(weights*values, axis=1)
    return output
