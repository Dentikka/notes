"""Sunroom Postcard. Alternating bass and a syncopated upper line on one steel guitar."""

import os
from fractions import Fraction as Q

from notes import Note, Room, Song, SteelGuitar, Track, place

# Bass string and three upper voices, low to high.
OPEN = (64, 59, 55, 50, 45, 40)
GRIPS = {
    "C": ((5, 48), (4, 52), 55, 60, 64),
    "Am": ((5, 45), (4, 52), 57, 60, 64),
    "F": ((6, 41), (5, 48), 57, 60, 65),
    "G": ((6, 43), (4, 50), 55, 59, 67),
    "Em": ((6, 40), (5, 47), 55, 59, 64),
    "A7": ((5, 45), (4, 52), 55, 61, 64),
    "Dm": ((4, 50), (5, 45), 57, 62, 65),
    "G7": ((6, 43), (4, 50), 55, 59, 65),
}
# Melody notes in sixteenth positions.
MELODY = [
    ("C", [(0, 64), (3, 67), (7, 69), (10, 67), (14, 64)]),
    ("Am", [(0, 60), (6, 64), (10, 67), (12, 64)]),
    ("F", [(0, 65), (3, 69), (7, 72), (10, 69), (14, 67)]),
    ("G", [(0, 67), (6, 62), (10, 59)]),
    ("C", [(0, 64), (3, 67), (7, 69), (10, 67), (14, 64)]),
    ("A7", [(0, 61), (4, 64), (7, 67), (10, 69)]),
    ("Dm", [(0, 65), (3, 64), (6, 62), (10, 65)]),
    ("G7", [(0, 67), (4, 65), (7, 62), (10, 59), (14, 62)]),
    ("Em", [(0, 67), (3, 71), (7, 72), (10, 71), (14, 67)]),
    ("Am", [(0, 69), (4, 72), (7, 76), (12, 72)]),
    ("Dm", [(0, 74), (3, 72), (7, 69), (10, 65), (14, 64)]),
    ("G7", [(0, 62), (6, 65), (10, 67)]),
    ("C", [(0, 64), (3, 67), (7, 69), (10, 67), (14, 64)]),
    ("F", [(0, 65), (4, 69), (7, 72), (12, 69)]),
    ("G7", [(0, 67), (4, 62), (7, 65), (10, 64), (12, 59)]),
    ("C", [(0, 60), (6, 64), (10, 72)]),
]


def build(edge):
    events = []
    for i, (name, melody) in enumerate(MELODY):
        low, alt, third, second, first = GRIPS[name]
        power = (0.77, 0.67, 0.72, 0.63, 0.79, 0.78, 0.70, 0.74, 0.85, 0.89, 0.83, 0.76, 0.73, 0.68, 0.59, 0.56)[i]

        def add(t, w, key, gate, v, bar=i, amp=power, delay=0.0):
            assert 0 <= key - OPEN[w - 1] <= 14
            touch = amp * v
            start = Q(t, 4) + Q(1, 38) * (t % 2) + delay
            dur = min(gate, 3.988 - start)
            events.append(
                (bar * 4 + start, Note(key, dur, touch).param(string=w, pick_hardness=0.46 if w <= 3 else 0.51))
            )

        add(0, *low, 1.67 if i < 15 else 3.8, 1.0)
        if i < 15:
            add(8, *alt, 1.48, 0.88)
            if i in (0, 4, 8, 12):
                add(6, *low, 0.31, 0.62)
        else:
            add(0, *alt, 3.56, 0.81, delay=0.04)
        for t, k in melody:
            add(
                t,
                1 if k >= 64 else 2,
                k,
                1.27,
                1.04 if t in (0, 7) else 0.88,
                delay=0.085 if i == 15 and t == 0 else 0.014,
            )
        for t in [2, 5, 11] if i in (3, 7, 11) else [0, 6] if i == 15 else [2, 6, 12]:
            if any(k[0] == t for k in melody) and i != 15:
                continue
            add(t, 3, third, 0.61, 0.66, delay=0.055 if i == 15 else 0.0)
            if i < 15 and t != 2 and all(abs(m - t) > 1 or k >= 64 for m, k in melody):
                add(t, 2, second, 0.45, 0.57, delay=0.018)
        if i in (3, 7, 11):
            add(15, 1, first, 0.19, 0.53)
    inst = SteelGuitar.concert(body_coupling=(0.0, 1.0, 1.0), pick_edge=edge, sympathetic=0.30)
    track = Track("steel", inst, fx=(Room(decay=0.76, mix=0.065),))
    return Song(
        track(place(events, length=64)),
        title="Sunroom Postcard",
        key="C major",
        bpm=110,
        tempo=[(0, 104), (8, 109), (16, 112), (28, 108), (32, 116), (44, 110), (48, 107), (56, 97), (60, 78)],
        seed=618,
        sample_rate=44100,
        loudness=-22.0,
    )


song = build({"before": 0.0, "strings": (1.0, 0.0), "after": 1.0}[os.getenv("NOTES_SUNROOM", "after")])
