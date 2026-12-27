"""Sunlit Stone. A solo nylon-string waltz in A minor.

NOTES_STONE selects recital, finger, pick, old, steel or study.
Only recital has room returns, a stereo pair and phrase-level gain.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import ClassicalGuitar, Fader, Note, NylonGuitar, Room, Song, SteelGuitar, Track, place
from notes.engine.coil import OPEN

# A low bass and two inner strings in each left-hand position.
# The melody occupies the top two strings.
GRIPS = {
    "am": ((5, 45), (4, 52), (3, 57)),
    "f": ((6, 41), (4, 53), (3, 57)),
    "c": ((5, 48), (4, 52), (3, 55)),
    "g": ((6, 43), (4, 50), (3, 55)),
    "e": ((6, 40), (4, 50), (3, 56)),
    "d": ((4, 50), (3, 57), (2, 62)),
    "b": ((5, 47), (4, 53), (3, 57)),
    "a": ((5, 45), (4, 52), (3, 57)),
}
# Durations in eighths. The small upward answer on the E string
# comes back as a descent at the close of the middle section.
BARS = [
    ("am", "64:3 60:1 62h:1 64:1"),
    ("f", "65:2 64:1 62:1 60:2"),
    ("c", "67:3 64h:1 62:2"),
    ("g", "59:2 62:2 67:2"),
    ("d", "65:3 64:1 65h:1 69:1"),
    ("am", "67:1 65:1 64:2 60:2"),
    ("e", "59:1 62:1 64:2 68:2"),
    ("am", "69:4 -:1 64:1"),
    ("c", "67:2 69:1 67h:1 64:2"),
    ("g", "62:2 59:1 62:1 67:2"),
    ("am", "69:3 67:1 64:1 60:1"),
    ("e", "59:2 62:1 64:1 68:2"),
    ("f", "69:2 65:1 64h:1 60:2"),
    ("c", "67:3 64:1 62:1 60h:1"),
    ("b", "62:2 65:2 69:2"),
    ("e", "68:2 65:1 64h:1 62:2"),
    ("am", "64:3 60:1 62h:1 64:1"),
    ("f", "65:2 69:1 67h:1 65:2"),
    ("c", "67:3 64:1 60:2"),
    ("g", "59:1 62:1 67:2 65:2"),
    ("d", "65:2 64:1 65h:1 69:2"),
    ("am", "67:1 65:1 64:3 60:1"),
    ("e", "59:2 62:1 64:1 68:2"),
    ("a", "69:6"),
]
TEMPO = [
    (0, 82),
    (3, 85),
    (9, 88),
    (18, 84),
    (21, 74),
    (23, 79),
    (24, 90),
    (30, 93),
    (36, 91),
    (42, 94),
    (45, 83),
    (47, 71),
    (48, 81),
    (54, 85),
    (60, 82),
    (66, 76),
    (68, 64),
    (69, 57),
]
LENGTH = 72


def score():
    events = []

    def add(beat, wire, pitch, length, vel, **changes):
        assert 0 <= pitch - OPEN[wire - 1] <= 7
        note = Note(pitch, Fraction(str(round(length, 5))), vel).param(string=wire, **changes)
        events.append((Fraction(str(round(beat, 5))), note))

    for i, (shape, phrase) in enumerate(BARS):
        bass, middle, high = GRIPS[shape]
        start = i * 3
        forte = 8 <= i <= 15
        amount = 1.04 if forte else 0.95 if i in (0, 7, 16, 22, 23) else 1.0
        if i == 23:
            for k, (string, pitch) in enumerate([bass, middle, high, (2, 60)]):
                add(start + 0.058 * k, string, pitch, 2.88 - 0.06 * k, 0.49 - 0.037 * k)
        else:
            add(start, *bass, 2.25 if i % 4 != 3 else 1.8, 0.51 * amount)
            # Short arpeggios pivot into a waltz accompaniment in the middle.
            if forte:
                for pos in (1.0, 2.0):
                    add(start + pos, *middle, 0.65, 0.41 * amount)
                    add(start + pos + 0.027, *high, 0.56, 0.395 * amount)
            else:
                add(start + 0.51, *middle, 1.31, 0.416 * amount)
                add(start + 1.018, *high, 1.26, 0.429 * amount)
                if i not in (7, 15, 22):
                    add(start + 2.036, *middle, 0.79, 0.375 * amount)
                if i in (0, 2, 4, 8, 16, 18, 20):
                    add(start + 2.525, *high, 0.35, 0.33 * amount)
        tick = 0
        for word in phrase.split():
            code, duration = word.split(":")
            w = int(duration)
            if code != "-":
                pitch = int(code.rstrip("h"))
                wire = 1 if pitch >= 64 else 2
                accel = 0.014 if tick % 2 else 0.0
                lag = 0.237 if i == 23 else (0.026 if not tick else accel)
                vel = (0.803 if not tick else 0.746 if w >= 2 else 0.663) * amount
                lift = 3.3 + 0.32 * max(0, pitch - 64)
                params = dict(source_gain_db=lift)
                if code.endswith("h"):
                    params.update(legato=True, source_gain_db=lift + 2.7)
                if w >= 3:
                    params.update(vibrato=0.039 if i != 23 else 0.062, vibrato_rate=4.82, vibrato_delay=0.29)
                add(start + tick / 2 + lag, wire, pitch, w / 2 - lag - 0.037, vel, **params)
            tick += w
        assert tick == 6
    return place(events, length=LENGTH)


def study():
    events = []
    for group, (wire, key) in enumerate(((6, 43), (4, 54), (2, 62), (1, 69))):
        for j, (style, vel) in enumerate((("finger", 0.60), ("pick", 0.60), ("pick", 0.90))):
            events.append((Fraction(3 * (3 * group + j), 2), Note(key, 1.15, vel).param(string=wire, technique=style)))
    source = ClassicalGuitar(width=0.0, pick_lead=0.0)
    return Song(
        Track("guitar", source)(place(events, length=18)),
        bpm=60,
        seed=217,
        title="Three strokes",
        sample_rate=44100,
        loudness=-23.0,
    )


def build(take):
    if take == "study":
        return study()
    if take not in ("recital", "finger", "pick", "old", "steel"):
        raise ValueError("unknown NOTES_STONE take")
    fx = ()
    if take == "old":
        model = NylonGuitar(damp_replucks=True)
    elif take == "steel":
        model = SteelGuitar(attack="prepared", pick_hardness=0.41)
    else:
        model = ClassicalGuitar(
            technique="pick" if take == "pick" else "finger",
            register_balance=0.8,
            width=0.94 if take == "recital" else 0.0,
            sympathetic=0.45,
        )
    if take == "recital":
        fx = (
            Fader(
                points=[
                    (0, -1.7),
                    (6, 0.35),
                    (12, -1.0),
                    (18, 1.0),
                    (23, -2.0),
                    (25, 0.3),
                    (32, 1.6),
                    (37, -0.3),
                    (43, 2.0),
                    (47, -1.7),
                    (48, -2.3),
                    (54, 0.25),
                    (61, 1.4),
                    (66, -0.2),
                    (69, -1.4),
                    (72, -4.0),
                ]
            ),
            Room(size=0.46, decay=1.02, mix=0.125, damp=0.5),
        )
    return Song(
        Track("guitar", model, fx=fx)(score()),
        bpm=82,
        tempo=TEMPO,
        key="A minor",
        meter="3/4",
        seed=719,
        sample_rate=44100,
        title="Sunlit Stone",
        loudness=-22.0,
    )


song = build(os.environ.get("NOTES_STONE", "recital"))
