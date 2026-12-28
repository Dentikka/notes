"""Porch Rain. A repeated high E turns into a cantabile line in C major."""

import os
from fractions import Fraction as Q

from notes import Note, Piano, Song, Track, place

# Upper key, lower arpeggio and the answering eighths.
CHART = [
    (76, (), (74, 72)),
    (76, (45, 52, 60), (72, 69)),
    (77, (41, 48, 57), (76, 72)),
    (74, (43, 50, 59), (71, 67)),
    (76, (48, 55, 64), (79, 81)),
    (79, (47, 55, 62), (76, 74)),
    (77, (45, 53, 60), (76, 72)),
    (74, (43, 50, 59), (67, 71)),
    (76, (48, 55, 64), (74, 72)),
    (76, (45, 52, 60), (72, 69)),
    (74, (41, 48, 57), (71, 67)),
    (72, (36, 43, 52), ()),
]
BRIDGE = [
    [(76, 3), (79, 1), (83, 2), (81, 2)],
    [(79, 4), (76, 1), (74, 2)],
    [(77, 2), (81, 1), (84, 3), (83, 1), (81, 1)],
    [(79, 3), (77, 1), (74, 2), (71, 1)],
]


def build(touch):
    events = []
    pedal = []
    for i, (key, harmony, answer) in enumerate(CHART):
        t = i * 4
        if harmony:
            for j, k in enumerate(harmony):
                at = (0.0, 0.54, 1.52)[j] if i != 11 else 0.09 * j
                strength = 0.32 if 4 <= i < 8 else 0.215 if i != 11 else 0.20
                events.append((t + at, Note(k, 3.54 - at if i == 11 else 1.87, strength * (1.0 - 0.09 * j))))
        if 4 <= i < 8:
            pedal.extend([(t + 0.09, 0.69), (t + 3.72, 0.0)])
            pos = 0
            for k, n in BRIDGE[i - 4]:
                v = (0.46 if n > 1 else 0.36) * (0.96, 1.0, 1.16, 0.83)[i - 4]
                events.append((t + Q(pos, 2), Note(k, Q(n, 2) - 0.026, v)))
                pos += n
        elif i == 11:
            events.append((t + 0.33, Note(key, 3.16, 0.24)))
            events.append((t + 1.5, Note(76, 2.0, 0.145)))
        else:
            velocity = (0.13, 0.16, 0.22, 0.21, 0.3, 0.3, 0.3, 0.3, 0.18, 0.155, 0.14)[i]
            for j in range(4):
                events.append((t + Q(3 * j, 4), Note(key, Q(3, 8), velocity)))
            for j, k in enumerate(answer):
                events.append((t + 3 + Q(j, 2), Note(k, 0.425, (0.29 - 0.04 * j) * (0.83 if i >= 8 else 1.0))))
    instrument = Piano.grand(
        register_model="balanced",
        damper_model="graded",
        stretch_tuning=1.0,
        unison_motion=1.0,
        touch_voicing=1.0,
        key_return=1.0,
        restrike=1.0,
        repetition_damping=1.0,
        hammer_reset=0.5,
        repeat_touch=touch,
    )
    part = Track("grand", instrument, sustain_pedal=pedal)(place(events, length=48))
    return Song(
        part,
        title="Porch Rain",
        key="C major",
        bpm=99,
        tempo=[(0, 94), (4, 98), (12, 94), (16, 103), (24, 108), (28, 92), (32, 97), (40, 89), (44, 69)],
        seed=681,
        sample_rate=44100,
        loudness=-23.0,
    )


song = build(float(os.getenv("NOTES_PORCH", "1")))
