"""Orchard Path. Alternating bass and a descending melody on a single steel-string guitar."""

import os
from fractions import Fraction as Q

from notes import Fader, Note, Room, Song, SteelGuitar, Track, place

# In standard tuning, left to right from low E. None mutes a string.
GRIPS = {
    "D": (None, None, 0, 2, 3, 2),
    "D/F#": (2, None, 0, 2, 3, 2),
    "G": (3, 2, 0, 0, 3, 3),
    "A": (None, 0, 2, 2, 2, 0),
    "Bm": (None, 2, 4, 4, 3, 2),
    "G6": (3, 2, 0, 0, 0, 0),
    "Em": (0, 2, 2, 0, 0, 0),
    "A7": (None, 0, 2, 0, 2, 0),
    "F#m/A": (None, 0, 4, 6, 5, 5),
    "G/D": (None, None, 0, 0, 0, 10),
}
# Chord, intensity, half-beat index and melody pitch. The thumb keeps
# the first beat free to ring underneath the changing upper voices.
CHART = [
    ("D/F#", 0.66, [(0, 66), (3, 64), (4, 62), (6, 64)]),
    ("G", 0.63, [(0, 67), (3, 66), (4, 62), (7, 59)]),
    ("D", 0.61, [(0, 57), (2, 62), (4, 66), (5, 64), (6, 62)]),
    ("A", 0.55, [(0, 61), (3, 59), (4, 57)]),
    ("Bm", 0.67, [(0, 66), (3, 64), (4, 62), (6, 66)]),
    ("G6", 0.65, [(0, 67), (2, 69), (5, 67), (6, 64)]),
    ("Em", 0.60, [(0, 59), (3, 62), (4, 64), (6, 67)]),
    ("A7", 0.64, [(0, 69), (4, 67), (6, 64)]),
    ("F#m/A", 0.77, [(0, 66), (2, 69), (3, 71), (5, 69), (6, 66)]),
    ("G/D", 0.78, [(0, 67), (3, 71), (4, 74), (7, 71)]),
    ("Bm", 0.72, [(0, 69), (2, 66), (4, 62), (6, 59)]),
    ("A7", 0.55, [(0, 61), (3, 64), (5, 62), (6, 61)]),
    ("D/F#", 0.58, [(0, 66), (3, 64), (4, 62), (6, 64)]),
    ("G6", 0.55, [(0, 67), (3, 66), (4, 62), (7, 59)]),
    ("A7", 0.48, [(0, 57), (2, 59), (3, 61), (4, 64), (6, 61)]),
    ("D", 0.54, [(0, 62)]),
]
OPEN = (64, 59, 55, 50, 45, 40)
END = len(CHART) * 4


def build(mode):
    settings = {"old": 0.0, "plates": (0.0, 1.0, 1.0), "full": 1.0}
    events = []
    for i, (name, weight, top) in enumerate(CHART):
        grip = GRIPS[name]
        strings = [6 - j for j, x in enumerate(grip) if x is not None]
        bass = strings[0]
        pattern = []

        def add(t, wire, pitch, gate, power, hardness, target=pattern):
            assert 0 <= pitch - OPEN[wire - 1] <= 20
            target.append((Q(t), wire, pitch, gate, power, hardness))

        if i == 15:
            for j, wire in enumerate(strings):
                add(Q(j, 12), wire, OPEN[wire - 1] + grip[6 - wire], 3.64 - 0.09 * j, weight * (1.0 - 0.04 * j), 0.32)
        else:
            add(0, bass, OPEN[bass - 1] + grip[6 - bass], 3.76, weight, 0.33)
            for tick, pitch in top:
                wire = 1 if pitch >= 64 else 2 if pitch >= 59 else 3
                add(Q(tick, 2) + Q(1, 48), wire, pitch, 1.56, weight * (1.09 if tick in (0, 4) else 0.91), 0.49)
            for tick, j in [(1, 1), (3, 2), (4, 1), (5, 2), (7, 1)]:
                wire = strings[j]
                if wire == 1 or (i in (3, 7, 11, 14) and tick >= 5):
                    continue
                t = Q(tick, 2)
                if any(w == wire and abs(t - s) < 0.42 for s, w, *_ in pattern):
                    continue
                add(t, wire, OPEN[wire - 1] + grip[6 - wire], 0.81, weight * (0.81 if tick == 4 else 0.61), 0.38)
        for t, wire, key, gate, v, hard in pattern:
            length = min(Q(str(gate)), 4 - t - Q(1, 64))
            events.append((i * 4 + t, Note(key, length, v).param(string=wire, pick_hardness=hard)))
    source = SteelGuitar.concert(body_coupling=settings[mode], sympathetic=0.34)
    fx = (
        Fader(points=[(0, -0.8), (15, -0.32), (30, 0.5), (37, 0.74), (46, 0.12), (52, -0.65), (63.9, -1.85)]),
        Room(decay=0.93, mix=0.12, size=0.51),
    )
    return Song(
        Track("steel", source, fx=fx)(place(events, length=END)),
        title="Orchard Path",
        key="D major",
        sample_rate=44100,
        bpm=106,
        seed=712,
        loudness=-21.8,
        tempo=[
            (0, 104),
            (8, 109),
            (14, 101),
            (16, 110),
            (24, 108),
            (31, 101),
            (32, 114),
            (40, 110),
            (46, 98),
            (48, 104),
            (56, 97),
            (60, 82),
        ],
    )


song = build(os.getenv("NOTES_ORCHARD", "plates"))
