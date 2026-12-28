"""Ripple Key. A pulse passes between a high repeated A and a descending bass."""

import os
from fractions import Fraction as Q

from notes import Note, Piano, Song, Track, place


def build(strength, escapement=0.0):
    events = []

    # Tick lengths in twenty-fourths of a quarter. Each group is one physical key.
    def run(bar, key, widths, touch, start=0):
        pos = start
        for width in widths:
            events.append((bar * 4 + Q(pos, 24), Note(key, Q(width, 48), touch)))
            pos += width
        assert pos <= 96

    def add(bar, tick, key, width, touch):
        events.append((bar * 4 + Q(tick, 24), Note(key, Q(width, 24), touch)))

    rising = (16, 14, 12, 10, 9, 8, 7, 6, 5, 4)
    run(0, 69, rising, 0.164)
    run(1, 69, (12, 10, 8, 6, 6, 6), 0.193)
    add(1, 48, 67, 16, 0.255)
    add(1, 66, 64, 22, 0.29)
    for i, (root, fifth, key, answer) in enumerate(
        [
            (41, 48, 69, 72),
            (40, 47, 67, 71),
            (38, 45, 65, 69),
            (40, 47, 64, 68),
            (45, 52, 72, 76),
            (43, 50, 71, 74),
            (41, 48, 69, 72),
            (40, 47, 68, 71),
        ],
        2,
    ):
        add(i, 0, root, 58, 0.28 if i < 6 else 0.35)
        add(i, 24, fifth, 38, 0.22 if i < 6 else 0.28)
        if i in (2, 4, 8):
            run(i, key, (12, 12, 12, 12), 0.205)
            add(i, 48, answer, 27, 0.355)
            add(i, 78, key, 15, 0.27)
        elif i in (3, 5, 9):
            add(i, 0, answer, 29, 0.37)
            add(i, 32, key, 14, 0.26)
            run(i, key, (8, 8, 6, 6, 6, 5, 5), 0.207, 48)
        else:
            add(i, 0, key, 22, 0.4)
            add(i, 24, answer, 34, 0.5)
            add(i, 60, answer + 1, 9, 0.29)
            add(i, 72, answer, 19, 0.36)
    run(10, 69, rising, 0.16)
    add(10, 0, 45, 72, 0.25)
    for t, k in [(0, 45), (4, 52), (8, 60), (12, 64), (24, 69)]:
        add(11, t, k, 86 - t, 0.19 if k < 69 else 0.24)
    piano = Piano.grand(
        register_model="balanced",
        damper_model="graded",
        stretch_tuning=1.0,
        unison_motion=1.0,
        restrike=1.0,
        repetition_damping=1.0,
        repeat_touch=1.0,
        hammer_reset=0.5,
        rapid_touch=strength,
        escapement=escapement,
        touch_voicing=1.0,
        key_return=1.0,
    )
    return Song(
        Track("grand", piano)(place(events, length=48)),
        title="Ripple Key",
        key="A minor",
        sample_rate=44100,
        bpm=116,
        seed=421,
        tempo=[(0, 112), (8, 116), (16, 118), (24, 113), (32, 118), (40, 111), (44, 75)],
        loudness=-23.0,
    )


song = build(float(os.getenv("NOTES_RIPPLE", "1")), float(os.getenv("NOTES_ESCAPEMENT", "0")))
