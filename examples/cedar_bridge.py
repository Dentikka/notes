"""Cedar Bridge. A single steel-string guitar in seven, grouped 3 + 2 + 2."""

import os
from fractions import Fraction

from notes import Fader, Note, Room, Song, SteelGuitar, Track, place, strum

OPEN = (64, 59, 55, 50, 45, 40)
GRIPS = {
    "e": (0, 2, 2, 0, 0, 0),
    "c": (None, 3, 2, 0, 1, 0),
    "d": (None, None, 0, 2, 3, 2),
    "g": (3, 2, 0, 0, 0, 3),
    "a": (None, 0, 2, 2, 1, 0),
    "b": (None, 2, 1, 2, 0, 2),
    "f": (None, None, 3, 2, 1, 0),
    "h": (None, 2, 0, 0, 0, 3),
}
CHART = tuple("ecdgecabgdhceadbfaceecdgecbe")
TAKES = ("room", "dry", "old", "body", "sweep", "plain")
LENGTH = Fraction(7 * len(CHART), 2)
TEMPO = [
    (0, 95),
    (7, 99),
    (14, 102),
    (24.5, 92),
    (28, 105),
    (35, 109),
    (42, 106),
    (49, 110),
    (54, 96),
    (56, 88),
    (63, 93),
    (68, 86),
    (70, 100),
    (77, 105),
    (84, 102),
    (91, 95),
    (94, 76),
]
# Time within each bar is in eighths. Guitar notes are (tick, MIDI, gate),
# with a negative pitch for a note played by the fretting hand.
CALL = [(0.95, 64, 0.98), (2, -67, 0.9), (3, 66, 1.9), (5, -64, 1.9)]
MELODY = {
    0: CALL,
    1: [(1, 60, 1.0), (2, -62, 0.94), (3, 64, 2.0), (5, 60, 1.65)],
    2: [(0.98, 62, 1.9), (3, 66, 0.96), (4, -67, 0.96), (5, -66, 1.8)],
    3: [(0, 59, 2.0), (2, 55, 0.86), (3, 59, 1.8), (5, 62, 1.5)],
    4: [(1, 64, 0.98), (2, -67, 0.94), (3, 71, 1.92), (5, -69, 0.97), (6, -67, 0.94)],
    5: [(1, 64, 1.86), (3, 60, 1.9), (5, 55, 1.6)],
    6: [(1, 57, 1.7), (3, 60, 0.96), (4, -62, 0.95), (5, 64, 1.65)],
    7: [(1, 59, 1.8), (3, 63, 1.2), (5, 66, 1.36)],
    16: [(0.98, 65, 2.0), (3, -64, 1.95), (5, 60, 1.7)],
    17: [(1, 59, 1.95), (3, -60, 1.5), (5, 57, 1.64)],
    18: [(1, 55, 1.7), (3, 60, 1.93), (5, -62, 0.95), (6, -63, 0.96)],
    19: [(1, 64, 4.4)],
    20: CALL,
    21: [(1, 60, 1.0), (2, -62, 0.96), (3, 64, 1.85), (5, 67, 1.84)],
    22: [(0.98, 69, 1.82), (3, 66, 1.97), (5, -67, 1.0)],
    23: [(1, 62, 2.0), (3, 59, 2.0), (5, 55, 1.55)],
}
# The strummed section answers the first figure at the top of each grip.
ANSWERS = {
    8: [(3, 71, 1.1), (5, 69, 1.4)],
    9: [(3, 66, 0.98), (4, -67, 0.9), (5, -66, 1.58)],
    10: [(3, 62, 1.62), (5, 59, 1.3)],
    11: [(3, 60, 1.3), (5, 64, 1.75)],
    12: [(3, 67, 0.98), (4, -69, 0.96), (5, -71, 1.61)],
    13: [(3, 72, 1.05), (5, -71, 1.37)],
    14: [(3, 69, 1.94), (5, -66, 1.42)],
    15: [(3, 63, 1.0), (5, 59, 1.25)],
    24: [(3, 67, 0.98), (4, -66, 0.94), (5, -64, 1.87)],
    25: [(3, 62, 0.93), (4, -60, 0.96), (5, 55, 1.44)],
    26: [(3, 59, 1.43), (5, 63, 1.23)],
}


def score_line(take):
    parts = []
    expressive = take in ("room", "dry", "sweep")
    for bar, s in enumerate(CHART):
        grip = GRIPS[s]
        root = 6 - next(i for i, f in enumerate(grip) if f is not None)
        softer = 16 <= bar < 20
        shape = 0.82 if softer else 1.03 if 8 <= bar < 16 else 0.98

        def put(t, part, bar=bar):
            parts.append((Fraction(7 * bar, 2) + Fraction(str(t)) / 2, part))

        def pluck(t, wire, pitch, length, level, put=put, shape=shape, slide=0.0):
            key = abs(pitch)
            assert 0 <= key - OPEN[wire - 1] <= 14, (wire, pitch)
            params = dict(string=wire, pick_hardness=0.375 if wire > 3 else 0.46)
            if pitch < 0:
                params.update(legato=True)
            if slide:
                params.update(slide=slide, slide_time=0.065)
            note = Note(key, Fraction(str(length)) / 2, shape * level).param(**params)
            put(t, note)

        def brush(t, width, level, up=False, top=False, bar=bar, grip=grip, put=put, shape=shape):
            hand = ("quick" if up else "brush") if expressive else "even"
            form = (None, None, None, *grip[3:]) if top else grip
            part = strum(
                form, Fraction(str(width)) / 2, vel=shape * level, stroke=hand, direction="up" if up else "down"
            )
            put(t, part.param(strum_group=f"bar-{bar}-{t}"))

        if bar == 27:
            brush(0, 6.6, 0.67)
            continue
        if bar in ANSWERS:
            brush(0, 2.0, 0.68 if bar not in (8, 12, 24) else 0.765)
            if bar in (8, 10, 12, 14, 24, 26):
                brush(2.0, 0.76, 0.46, True, True)
            else:
                pluck(2.0, root, OPEN[root - 1] + grip[6 - root], 0.68, 0.54)
            # Alternate lower strings on the short replies.
            if bar not in (15, 26):
                pluck(3.018, root, OPEN[root - 1] + grip[6 - root], 1.61, 0.585)
                if root > 4:
                    pluck(5.017, 4, 50 + grip[2], 1.4, 0.51)
        else:
            pluck(0, root, OPEN[root - 1] + grip[6 - root], 2.96, 0.695)
            if bar in (3, 7, 19, 23):
                if bar == 19:
                    brush(5.64, 1.19, 0.47, True, True)
                else:
                    pluck(4.09, 4, 50 + grip[2], 1.55, 0.47)
            else:
                inner = 4 if root != 4 else 3
                pluck(2.02, inner, OPEN[inner - 1] + grip[6 - inner], 1.9, 0.45)
                pluck(3.045, root, OPEN[root - 1] + grip[6 - root], 1.35, 0.565)
                if bar not in (16, 17):
                    pluck(5.018, inner, OPEN[inner - 1] + grip[6 - inner], 1.35, 0.435)
        phrase = MELODY.get(bar, ANSWERS.get(bar, ()))
        for j, (t, p, length) in enumerate(phrase):
            wire = 1 if abs(p) >= 64 else 2 if abs(p) >= 59 else 3
            if j + 1 < len(phrase) and phrase[j + 1][1] < 0:
                # The fretting hand keeps the string moving into the next stop.
                length = round(phrase[j + 1][0] - t, 3)
            slide = -2.0 if (bar, t) in ((8, 3), (13, 3)) else 0.0
            pluck(t, wire, p, length, 0.73 if t == 3 else 0.675 if t == 5 else 0.615, slide=slide)
    return place(parts, length=LENGTH)


def build(take):
    if take not in TAKES:
        raise ValueError(take)
    if take == "room":
        guitar = SteelGuitar.concert(sympathetic=0.38)
    elif take in ("dry", "body"):
        guitar = SteelGuitar.concert()
    elif take == "plain":
        guitar = SteelGuitar()
    else:
        guitar = SteelGuitar.responsive()
    fx = ()
    if take == "room":
        fx = (
            Fader(
                points=[
                    (0, -0.7),
                    (7, 0.36),
                    (16, 1.0),
                    (26, -0.25),
                    (28, -0.35),
                    (40, 0.3),
                    (50, 0.86),
                    (55, -0.9),
                    (56, -2.0),
                    (67, -1.0),
                    (70, 0.25),
                    (78, 0.95),
                    (84, 0.23),
                    (93, -0.7),
                    (98, -3.0),
                ]
            ),
            Room(size=0.48, decay=1.13, damp=0.51, mix=0.142),
        )
    music = Track("steel", guitar, fx=fx)(score_line(take))
    return Song(
        music,
        bpm=95,
        tempo=TEMPO,
        meter="7/8",
        key="E minor",
        seed=412,
        title="Cedar Bridge",
        sample_rate=44100,
        loudness=-21.8,
    )


song = build(os.environ.get("NOTES_CEDAR", "room"))
