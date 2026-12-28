"""Gestures with every contact on the score clock."""

import math
import random
from fractions import Fraction

from notes.lang.music import BeatsLike, Music, Note, beats, place
from notes.lang.notation import hit


def _unit(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return float(value)


def trill(main, other, dur: BeatsLike = 1, *, pairs=4, rate_ratio=1.0, gate=0.98, vel=0.6, end_vel=None) -> Music:
    """Alternate two pitches with exact total duration and equal spacing within each pair.

    rate_ratio is final speed divided by initial speed. The speed changes
    geometrically between pairs. Gate is a fraction of each note's time
    slot. Dynamics are interpolated between the first and last pairs.
    Place the resolution separately after the gesture.
    """
    width = beats(dur)
    if type(pairs) is not int or pairs < 2 or width <= 0:
        raise ValueError("use at least two pairs and a positive duration")
    if isinstance(rate_ratio, bool) or not isinstance(rate_ratio, (int, float)) or not 1 / 16 <= rate_ratio <= 16:
        raise ValueError("rate_ratio must be in [1/16, 16]")
    hold = beats(gate)
    if not 0 < hold <= 1:
        raise ValueError("gate must be in (0, 1]")
    start = _unit(vel, "vel")
    finish = start if end_vel is None else _unit(end_vel, "end_vel")
    # Bound denominator growth before normalizing the pair weights.
    weights = [round(1_000_000 * rate_ratio ** (-i / (pairs - 1))) for i in range(pairs)]
    unit = width / (2 * sum(weights))
    parts = []
    t = Fraction()
    for i, weight in enumerate(weights):
        step = weight * unit
        strength = finish if i == pairs - 1 else start + (finish - start) * i / (pairs - 1)
        for pitch in (main, other):
            parts.append((t, Note(pitch, hold * step, strength)))
            t += step
    return place(parts, length=width)


def snare_flam(dur: BeatsLike = Fraction(1, 4), *, gap: BeatsLike = Fraction(1, 16), vel=0.80, grace=0.5) -> Music:
    """Grace stroke first, main accent at gap. Place the gesture gap beats before the intended accent."""
    width, space = beats(dur), beats(gap)
    if not 0 < space < width:
        raise ValueError("flam gap must be positive and shorter than dur")
    velocity = _unit(vel, "vel")
    soft = velocity * _unit(grace, "grace")
    return place([(0, hit("snare", space, soft)), (space, hit("snare", width - space, velocity))], length=width)


def snare_roll(dur: BeatsLike = 1, *, hits: int = 15, vel=0.5, end_vel=None, feel=1.0, seed=0) -> Music:
    """Evenly spaced or hand-played single strokes. First and final velocities are explicit.

    At 100 BPM, fifteen hits per beat gives about 40 ms per stroke.
    The seeded perturbation stays within a quarter of a subdivision.
    The first onset and total duration are exact. A continuous roll
    remains a sequence of fully editable drum notes in the IR and MIDI.
    """
    width = beats(dur)
    if type(hits) is not int or hits < 2 or width <= 0:
        raise ValueError("use at least two hits and a positive duration")
    v0 = _unit(vel, "vel")
    v1 = v0 if end_vel is None else _unit(end_vel, "end_vel")
    amount = _unit(feel, "feel")
    rng = random.Random(seed)
    step = width / hits
    result = []
    for i in range(hits):
        v = v0 + (v1 - v0) * i / (hits - 1)
        if i not in (0, hits - 1):
            v *= 1.0 + amount * ((0.045 if i % 2 == 0 else -0.045) + rng.uniform(-0.09, 0.09))
        bias = 0.064 if i % 2 else -0.064
        movement = round(10000 * amount * (bias + rng.uniform(-0.178, 0.178))) if i else 0
        start = step * (i + Fraction(movement, 10000))
        result.append((start, hit("snare", step / 2, min(1.0, v))))
    return place(result, length=width)


def snare_buzz(dur: BeatsLike = Fraction(1, 2), *, hits: int = 6, vel=0.69) -> Music:
    """One pressure stroke with successively shorter, weaker rebounds."""
    width = beats(dur)
    if type(hits) is not int or hits < 2 or width <= 0:
        raise ValueError("use at least two hits and a positive duration")
    v = _unit(vel, "vel")
    gaps = [Fraction(9, 10) ** i for i in range(hits)]
    scale = width / sum(gaps)
    parts = []
    t = Fraction()
    for i, interval in enumerate(gaps):
        strength = v * math.exp(-0.145 * i)
        parts.append((t, hit("snare", scale * interval / 2, strength)))
        t += scale * interval
    return place(parts, length=width)
