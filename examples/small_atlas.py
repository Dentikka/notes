"""Small Atlas. A solo grand crosses registers without reverb or delay."""

import os
from fractions import Fraction as Q

from notes import Note, Piano, Song, Track, place

# Root, fifth, two inner voices, and upper melody in eighths.
CHART = [
    (38, 45, 53, 60, "74/3 77/1 76/2"),
    (34, 41, 53, 57, "74/2 72/1 69/3"),
    (41, 48, 57, 64, "72/3 77/2 81/1"),
    (36, 43, 52, 58, "79/4 76/2"),
    (38, 45, 53, 60, "74/3 77/1 76/2"),
    (34, 41, 50, 57, "74/2 81/1 82/3"),
    (31, 38, 53, 58, "79/2 77/2 74/2"),
    (33, 40, 55, 61, "73/4 69/1"),
    (29, 36, 52, 57, "81/2 84/1 89/2 88/1"),
    (36, 43, 52, 60, "86/2 84/1 79/3"),
    (34, 41, 50, 57, "82/2 86/1 89/2 93/1"),
    (33, 40, 55, 61, "88/3 85/2 81/1"),
    (38, 45, 53, 60, "86/3 89/1 88/2"),
    (34, 41, 50, 57, "86/2 84/1 81/3"),
    (33, 40, 55, 61, "76/3 73/2 69/1"),
    (38, 45, 53, 62, "74/6"),
]
POWER = (0.45, 0.42, 0.49, 0.41, 0.53, 0.58, 0.52, 0.43, 0.57, 0.53, 0.63, 0.54, 0.51, 0.42, 0.36, 0.33)


def build(width):
    notes = []
    pedal = []
    for i, ((root, fifth, low, mid, line), v) in enumerate(zip(CHART, POWER, strict=True)):
        start = i * 3
        pedal.extend([(start + 0.07, 0.67 if i < 8 else 0.74), (start + 2.88, 0.0)])

        def add(t, key, gate, vel, bar=start):
            notes.append((bar + t, Note(key, min(2.98 - t, gate), vel)))

        add(0, root, 2.1, 0.96 * v)
        if i in (7, 15):
            for j, k in enumerate((fifth, low, mid)):
                add(0.13 + j * 0.14, k, 2.2, v * (0.84 - 0.04 * j))
        else:
            add(0.52, fifth, 1.31, v * 0.69)
            add(1.015, low, 1.0, v * 0.76)
            add(1.53, mid, 0.84, v * 0.65)
            if 4 <= i < 14:
                add(2.02, low, 0.79, v * 0.72)
                add(2.53, fifth, 0.38, v * 0.59)
        at = 0
        for word in line.split():
            key, n = map(int, word.split("/"))
            delay = 0.028 if at == 0 else 0.006
            add(Q(at, 2) + delay, key, n * 0.5 - 0.041, v * (1.12 if at == 0 else 0.88 if n == 1 else 1.0))
            at += n
        if i == 15:
            add(1.6, 81, 1.2, 0.23)
            add(2.1, 86, 0.88, 0.21)
    piano = Piano.grand(
        register_model="balanced",
        damper_model="graded",
        stretch_tuning=1.0,
        unison_motion=1.0,
        key_return=0.86,
        restrike=1.0,
        repetition_damping=1.0,
        touch_voicing=1.0,
        repeat_touch=0.8,
        fundamental_loss=(2.907323, -2.30848),
        stereo_width=width,
    )
    track = Track("grand", piano, sustain_pedal=pedal)
    return Song(
        track(place(notes, length=48)),
        title="Small Atlas",
        key="D minor",
        meter="6/8",
        seed=511,
        bpm=84,
        sample_rate=44100,
        loudness=-22.0,
        tempo=[(0, 79), (6, 84), (12, 87), (21, 75), (24, 90), (30, 94), (33, 81), (36, 84), (42, 71), (45, 56)],
    )


song = build(float(os.getenv("NOTES_ATLAS", ".85")))
