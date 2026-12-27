"""Willow Lane. Solo steel guitar in alternating-thumb style.

NOTES_WILLOW = room, responsive, previous, motion, touch, separate,
exercise or control. Each group uses a single performance.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import Fader, Note, Room, Song, SteelGuitar, Track, place
from notes.engine.coil import OPEN

# Thumb root, alternating bass on D and a quiet inner voice on G.
CHORDS = {
    "C": (5, 48, 52, 55),
    "E7": (6, 40, 50, 56),
    "Am": (5, 45, 52, 57),
    "A7": (5, 45, 52, 55),
    "G": (6, 43, 50, 55),
    "F": (6, 41, 53, 57),
    "D7": (5, 45, 50, 57),
    "Dm": (5, 45, 50, 57),
    "Fm": (6, 41, 53, 56),
    "Em": (6, 40, 52, 55),
    "C/G": (6, 43, 52, 55),
}

# The silent first eighth lets the thumb establish the pulse.
# '+' means a fretting hand change on the previous string.
BARS = [
    ("C", "-1 64:1 +67:2 64:1 62:1 +60:2"),
    ("E7", "59:2 64:1 +68:1 +67:1 +68:1 64:2"),
    ("Am", "-1 64:1 +69:2 +67:1 +64:1 60:2"),
    ("G", "62:3 +59:1 -2 62:1 64:1"),
    ("F", "65:2 +67:1 +65:1 60:1 65:1 +69:2"),
    ("C", "67:3 +64:1 62:1 +60:1 64:2"),
    ("D7", "66:1 +64:1 62:1 60:1 62:2 66:2"),
    ("G", "67:3 +65:1 62:2 -2"),
    ("C", "-1 64:1 +67:2 64:1 62:1 +60:2"),
    ("E7", "59:1 +62:1 64:3 +68:1 64:2"),
    ("Am", "69:2 +67:1 +64:1 60:2 +62:1 +60:1"),
    ("A7", "61:2 64:1 +67:1 +69:2 64:2"),
    ("Dm", "65:2 +64:1 62:1 65:3 +64:1"),
    ("C/G", "60:2 64:1 +67:1 64:2 60:2"),
    ("G", "-1 59:1 +62:2 65:1 +64:1 62:2"),
    ("C", "60:4 -2 64:1 +67:1"),
    ("F", "69:3 +67:1 +65:2 60:2"),
    ("Fm", "68:3 +67:1 +65:2 60:2"),
    ("Em", "67:2 +64:2 59:2 64:2"),
    ("Am", "60:1 +62:1 64:2 +67:1 +69:1 64:2"),
    ("D7", "66:3 +64:1 62:2 +60:2"),
    ("G", "59:1 +62:1 67:3 +65:1 62:2"),
    ("C", "64:1 +67:1 +64:2 60:1 +62:1 +60:2"),
    ("G", "59:3 62:1 65:2 -2"),
    ("C", "-1 64:1 +67:2 64:1 62:1 +60:2"),
    ("E7", "59:2 64:1 +68:1 +64:2 62:2"),
    ("Am", "60:1 64:1 +69:3 +67:1 +64:2"),
    ("G", "62:2 +59:2 62:1 64:1 +65:2"),
    ("F", "69:3 +67:1 +65:1 +64:1 60:2"),
    ("C/G", "64:2 +67:1 +64:1 60:2 64:2"),
    ("G", "62:2 +59:1 +62:1 65:2 62:2"),
    ("C", "60:6 -2"),
]
END = 4 * len(BARS)
TEMPO = [
    (0, 104),
    (4, 109),
    (16, 112),
    (26, 108),
    (30, 99),
    (32, 114),
    (45, 117),
    (56, 110),
    (60, 101),
    (62, 95),
    (64, 98),
    (71, 97),
    (77, 104),
    (84, 108),
    (91, 112),
    (94, 98),
    (96, 110),
    (105, 113),
    (113, 108),
    (120, 103),
    (122, 96),
    (123, 81),
    (124, 72),
    (126, 65),
]


def beat(tick):
    return tick // 2 + (0.585 if tick % 2 else 0.0)


def phrase():
    events = []

    def put(t, wire, key, dur, touch, **kw):
        assert 0 <= key - OPEN[wire - 1] <= 5, (wire, key)
        n = Note(key, Fraction(str(round(dur, 5))), touch).param(string=wire, **kw)
        events.append((Fraction(str(round(t, 5))), n))

    for i, (name, bar) in enumerate(BARS):
        root_wire, root, thumb, inner = CHORDS[name]
        start = i * 4
        soft = 16 <= i <= 19
        weight = 0.83 if soft else 1.07 if 8 <= i <= 14 else 1.01 if 24 <= i < 29 else 0.945
        if i == 31:
            for j, (wire, p) in enumerate(((5, 48), (4, 52), (3, 55), (2, 60), (1, 64))):
                put(start + 0.06 * j, wire, p, 2.86 - 0.06 * j, 0.645 - 0.038 * j, pick_hardness=0.41)
            put(start + 3.06, 5, 48, 0.25, 0.5, damp_strings=(1, 2, 3, 4, 6))
            continue
        put(start, root_wire, root, 1.31 if soft else 0.79, 0.61 * weight, pick_hardness=0.37)
        put(start + 0.994, 4, thumb, 0.7 if soft else 0.52, 0.49 * weight, pick_hardness=0.34)
        if i not in (7, 15, 23):
            alt = 43 if name == "C" else 40 if name in ("Am", "A7") else root
            alt_wire = 6 if name in ("C", "Am", "A7") else root_wire
            put(start + 2.0, alt_wire, alt, 0.76, 0.53 * weight, pick_hardness=0.38)
            if not soft:
                put(start + 3.009, 4, thumb, 0.59, 0.488 * weight, pick_hardness=0.36)
        if i in (0, 2, 4, 6, 9, 10, 12, 16, 17, 18, 19, 21, 24, 26, 28):
            put(start + 1.6, 3, inner, 0.62, 0.44 * weight, pick_hardness=0.42)
        if i in (3, 7, 15, 23):
            walks = {3: [47, 45, 43], 7: [43, 45, 47], 15: [48, 45, 43], 23: [43, 45, 47]}
            for off, p in zip([2.57, 3.015, 3.58], walks[i], strict=True):
                if i == 3 and off > 2.9:
                    continue
                put(start + off, 6 if p < 45 else 5, p, 0.31, 0.52 if off > 3.4 else 0.48, pick_hardness=0.37)
        cursor = 0
        notes = []
        for word in bar.split():
            if word.startswith("-"):
                cursor += int(word[1:])
                continue
            pitch, size = map(int, word.lstrip("+").split(":"))
            legato = word.startswith("+")
            wire = 1 if pitch >= 64 else 2
            if legato:
                assert notes and notes[-1][2] == wire
            late = 0.013 if legato else (0.022 if cursor % 2 else 0.01)
            notes.append((cursor, pitch, wire, size, legato, beat(cursor) + late))
            cursor += size
        assert cursor == 8
        for j, (tick, p, wire, w, slur, pos) in enumerate(notes):
            finish = beat(tick + w)
            nxt = notes[j + 1] if j + 1 < len(notes) else None
            duration = nxt[-1] - pos - 0.009 if nxt and nxt[4] else (finish - pos) * (0.965 if soft or w >= 2 else 0.88)
            vel = (0.776 if tick in (0, 4) else 0.737 if w >= 2 else 0.681) * weight
            if tick == 7:
                vel *= 0.94
            params = dict(pick_hardness=0.385 if soft else 0.48, source_gain_db=2.65 if wire == 1 else 2.2)
            if slur:
                params.update(legato=True)
            if w >= 3 and p > OPEN[wire - 1]:
                params.update(vibrato=0.034, vibrato_rate=4.66, vibrato_delay=0.215)
            put(start + pos, wire, p, duration, vel, **params)
    return place(events, length=END)


def exercise(src):
    # The upper and lower strings take turns with the same three-note gesture.
    events = []
    for i, (wire, key) in enumerate(((5, 47), (3, 57), (2, 60), (1, 65))):
        for j, (offset, p, dur) in enumerate(((0, key, 0.48), (0.5, key + 2, 0.48), (1.0, key, 0.81))):
            n = Note(p, dur, 0.76 if not j else 0.68).param(string=wire, legato=bool(j))
            events.append((i * 3 + offset, n))
    return Song(
        Track("steel", src)(place(events, length=12)),
        meter="3/4",
        bpm=72,
        sample_rate=44100,
        seed=738,
        title="Changing frets",
        loudness=-23.0,
    )


def build(take):
    models = {
        "room": SteelGuitar.responsive(sympathetic=0.73),
        "responsive": SteelGuitar.responsive(),
        "previous": SteelGuitar(attack="prepared"),
        "motion": SteelGuitar(attack="prepared", tension=1.0),
        "touch": SteelGuitar.responsive(linked_stops=False, tension=0.0),
        "separate": SteelGuitar.responsive(linked_stops=False),
        "exercise": SteelGuitar.responsive(),
        "control": SteelGuitar.responsive(linked_stops=False),
    }
    source = models[take]
    if take in ("exercise", "control"):
        return exercise(source)
    fx = ()
    if take == "room":
        ride = Fader(
            points=[
                (0, -1.0),
                (8, 0.0),
                (23, 1.0),
                (31, -1.7),
                (32, 0.25),
                (48, 1.04),
                (56, 0.5),
                (62, -1.3),
                (64, -2.4),
                (76, -0.8),
                (87, 0.61),
                (94, -1.9),
                (96, 0.4),
                (110, 1.4),
                (116, 0.5),
                (123, -0.8),
                (128, -4.5),
            ]
        )
        fx = (ride, Room(size=0.47, decay=0.97, damp=0.52, mix=0.133))
    track = Track("steel", source, fx=fx)
    return Song(
        track(phrase()),
        bpm=104,
        tempo=TEMPO,
        meter="4/4",
        key="C major",
        sample_rate=44100,
        seed=738,
        title="Willow Lane",
        loudness=-21.8,
    )


song = build(os.environ.get("NOTES_WILLOW", "room"))
