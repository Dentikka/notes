"""Still Water. Piano miniature in C sharp minor, opening into E major."""

import os
from fractions import Fraction as Q

from notes import Note, Piano, Room, Song, Track, place

# Bass, fifth, inside voices, then the melody in eighth-note units.
BARS = [
    ((37, 44, 52, 59), "76/5 75/1 73/2"),
    ((33, 40, 52, 61), "71/2 73/2 76/4"),
    ((40, 47, 56, 63), "78/2 80/5 76/1"),
    ((35, 42, 51, 59), "75/6 71/2"),
    ((37, 44, 52, 59), "76/3 75/1 73/2 80/2"),
    ((33, 40, 49, 56), "81/6 80/1 76/1"),
    ((30, 37, 49, 57), "73/2 76/2 78/4"),
    ((32, 39, 48, 54), "75/4 72/3 68/1"),
    ((33, 40, 52, 61), "69/2 73/1 76/1 81/4"),
    ((35, 42, 51, 59), "83/5 81/1 78/2"),
    ((32, 40, 52, 59), "80/2 78/1 76/1 83/4"),
    ((37, 44, 52, 61), "85/6 83/1 80/1"),
    ((33, 40, 52, 61), "76/5 75/1 73/2"),
    ((35, 42, 51, 59), "71/2 75/2 78/4"),
    ((40, 47, 56, 63), "80/4 78/2 75/2"),
    ((28, 40, 47, 56), "76/8"),
]
notes = []
pedal = []
for i, (chord, phrase) in enumerate(BARS):
    start = 4 * i
    strength = (0.87, 0.94, 1.0, 0.86, 0.98, 1.05, 0.94, 0.82, 0.96, 1.04, 1.07, 1.1, 0.94, 0.89, 0.86, 0.75)[i]
    order = [(0, 0), (1, 1), (2, 2), (3, 3), (5, 2), (6, 1)]
    if i in (0, 3, 7, 11, 15):
        order = order[:4]
    if i == 0:
        order = []
    if i == 15:
        order = [(0, 0), (0.28, 1), (0.48, 2), (0.76, 3), (1.2, 2)]
    for j, (tick, idx) in enumerate(order):
        at = Q(str(tick)) / 2
        gate = min(Q(15, 4) - at, Q(13, 10) if idx else Q(21, 10))
        if i == 15:
            gate = Q(15, 4) - at
        pitch = chord[idx] if i != 15 or j != 4 else 64
        notes.append((start + at, Note(pitch, gate, strength * (0.46 if idx == 0 else 0.34 if idx == 3 else 0.38))))
    total = 0
    for word in phrase.split():
        key, n = map(int, word.split("/"))
        delay = Q(1, 48) if total == 0 and i else Q(0)
        if i == 15:
            delay = Q(7, 10)
        dur = Q(n, 2) - delay - Q(1, 32)
        notes.append(
            (start + Q(total, 2) + delay, Note(key, dur, strength * (0.69 if n >= 4 else 0.61 if n >= 2 else 0.53)))
        )
        total += n
    assert total == 8
    if i and i not in (7, 11):
        pedal.extend([(start + Q(1, 10), 0.53 if i < 12 else 0.43), (start + Q(15, 4), 0.0)])

model = Piano.grand(
    register_model="balanced",
    stretch_tuning=1.0,
    damper_model="graded",
    key_return=1.0,
    restrike=1.0,
    repetition_damping=1.0,
    unison_motion=float(os.getenv("NOTES_WATER", "1")),
)
keys = Track("piano", model, sustain_pedal=pedal, fx=(Room(decay=1.25, damp=0.58, mix=0.105),))
song = Song(
    keys(place(notes, length=64)),
    bpm=79,
    key="C# minor",
    title="Still Water",
    tempo=[
        (0, 79),
        (4, 84),
        (12, 81),
        (16, 85),
        (24, 87),
        (28, 76),
        (32, 88),
        (40, 90),
        (44, 84),
        (48, 81),
        (56, 74),
        (59, 62),
        (60, 59),
    ],
    sample_rate=44100,
    loudness=-23.0,
    seed=241,
)
