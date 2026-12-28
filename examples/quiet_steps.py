"""Quiet Steps. A study in E minor for light repeated notes without pedal."""

import os
from fractions import Fraction as Q

from notes import Note, Piano, Song, Track, place

# The moving voice answers an ostinato with the same three-note descent.
# Each bar contains six eighth notes, with the repeat groups subdivided.
CHART = "eCGDeCaBeCGDaeBe"
BASS = dict(e=(40, 47), C=(36, 43), G=(43, 50), D=(38, 45), a=(45, 52), B=(35, 42))
MELODY = [
    (71, 67, 64),
    (72, 71, 67),
    (74, 71, 67),
    (69, 66, 62),
    (71, 67, 64),
    (76, 74, 72),
    (72, 71, 69),
    (71, 66, 63),
    (76, 71, 67),
    (79, 76, 72),
    (78, 74, 71),
    (74, 69, 66),
    (72, 71, 69),
    (71, 67, 64),
    (66, 63, 59),
    (64, 59, 52),
]
notes = []


def put(bar, at, key, length, v):
    notes.append((3 * bar + Q(at), Note(key, Q(length), v)))


def taps(bar, at, key, count, step, v):
    for i in range(count):
        put(bar, at + i * step, key, step * Q(3, 5), v)


for bar, (harmony, melody) in enumerate(zip(CHART, MELODY, strict=True)):
    root, fifth = BASS[harmony]
    a, b, c = melody
    if bar == 15:
        for i, k in enumerate((40, 47, 52, 59, 64, 67)):
            put(bar, Q(i, 18), k, Q(11, 4) - Q(i, 18), 0.33 + 0.022 * i)
        break
    if bar not in (0, 1, 7):
        put(bar, 0, root, Q(7, 4), 0.37 if bar < 8 else 0.44)
        put(bar, Q(1, 2), fifth, Q(5, 4), 0.31)
    if bar < 4:
        taps(bar, 0, a, 6, Q(1, 4), 0.29 + 0.02 * bar)
        put(bar, Q(3, 2), b, Q(3, 4), 0.53)
        put(bar, Q(5, 2), c, Q(2, 5), 0.44)
    elif bar < 8:
        put(bar, 0, a, Q(5, 6), 0.54)
        put(bar, 1, b, Q(5, 12), 0.47)
        taps(bar, Q(3, 2), c, 9, Q(1, 6), 0.24 + 0.022 * (bar - 4))
    elif bar < 12:
        taps(bar, 0, a, 4, Q(1, 4), 0.53)
        put(bar, 1, b, Q(2, 3), 0.59)
        taps(bar, 2, c, 6, Q(1, 6), 0.34)
    else:
        taps(bar, 0, a, 6, Q(1, 6), 0.29)
        put(bar, 1, b, Q(3, 4), 0.47)
        put(bar, 2, c, Q(5, 6), 0.48 if bar == 14 else 0.4)

piano = Piano.grand(
    register_model="balanced",
    damper_model="graded",
    key_return=1.0,
    restrike=1.0,
    repetition_damping=1.0,
    hammer_reset=float(os.getenv("NOTES_RESET", "1")),
)
song = Song(
    Track("piano", piano)(place(notes, length=48)),
    title="Quiet Steps",
    key="E minor",
    meter="3/4",
    bpm=99,
    tempo=[(0, 99), (6, 105), (12, 104), (18, 108), (24, 114), (30, 111), (36, 103), (42, 92), (44, 75), (45, 64)],
    loudness=-23.0,
    sample_rate=44100,
    seed=192,
)
