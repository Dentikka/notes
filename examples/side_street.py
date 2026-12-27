"""Side Street. Electric guitar, steel strings and bass in a 3+3+2 pulse.

NOTES_STREET=trio, free, gate or previous. Three level-matched takes
isolate the electric part. The trio adds the steel and bass answers.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import BassGuitar, Cabinet, Note, Room, SingleCoilGuitar, Song, SteelGuitar, Track, place, strum
from notes.engine.coil import OPEN

CHART = "aFDEaFDECGaEDFGEaFDEa"
ROOTS = {"a": 33, "D": 38, "F": 29, "E": 28, "C": 36, "G": 31}
# Compact grips in low-to-high string order.
X = None
SHELLS = {
    "a": (X, X, 2, 2, 1, X),
    "F": (X, X, 3, 2, 1, X),
    "D": (X, X, 0, 2, 3, 1),
    "E": (X, X, 0, 1, 0, X),
    "C": (X, X, 2, 0, 1, X),
    "G": (X, X, 0, 0, 0, 3),
}

# Notes occupy fractions of a beat, including the sounding part of each short stroke.
THEME = [
    [
        (0, 64, 0.28),
        (0.5, 64, 0.13),
        (1.0, 67, 0.2),
        (1.5, 69, 0.65),
        (2.5, 72, 0.19),
        (3.0, 71, 0.33),
        (3.5, 69, 0.21),
    ],
    [(0, 65, 0.56), (1.0, 64, 0.18), (1.5, 60, 0.63), (2.5, 65, 0.15), (3.0, 69, 0.4)],
    [
        (0, 62, 0.32),
        (0.5, 62, 0.13),
        (1.0, 65, 0.17),
        (1.5, 69, 0.46),
        (2.0, 67, 0.16),
        (2.5, 65, 0.22),
        (3.0, 64, 0.41),
    ],
    [(0, 62, 0.41), (0.76, 60, 0.19), (1.5, 59, 0.55), (3.0, 56, 0.28), (3.51, 59, 0.18)],
]
LINES = [
    *THEME,
    THEME[0],
    THEME[1],
    [(0, 62, 0.37), (0.5, 62, 0.17), (1.0, 65, 0.16), (1.5, 69, 0.39), (2.5, 74, 0.24), (3.0, 72, 0.39)],
    [(0, 71, 0.4), (0.75, 68, 0.22), (1.5, 64, 0.36)],
    # Retreat to the middle strings for the acoustic melody.
    [(0, 55, 0.24), (1.5, 60, 0.34), (3, 55, 0.23)],
    [(0, 55, 0.24), (1.5, 59, 0.34), (3, 55, 0.2)],
    [(0, 57, 0.22), (1.5, 60, 0.31), (3, 57, 0.24)],
    [(0, 56, 0.21), (1.5, 59, 0.36), (3.5, 64, 0.21)],
    # Release the hand. The small repeated figure opens out into a longer line.
    [(0, 65, 1.34), (1.5, 69, 0.96), (2.5, 72, 0.43), (3, 74, 0.91)],
    [(0, 77, 1.32), (1.5, 76, 0.44), (2, 72, 0.94), (3, 69, 0.82)],
    [(0, 71, 0.68), (0.75, 74, 0.67), (1.5, 76, 1.32), (3, 74, 0.46), (3.5, 71, 0.39)],
    [(0, 68, 1.43), (1.5, 71, 0.78), (2.5, 64, 0.38), (3, 62, 0.4)],
    THEME[0],
    THEME[1],
    [(0, 62, 0.33), (0.5, 62, 0.17), (1, 65, 0.19), (1.5, 69, 0.52), (2.5, 74, 0.24), (3, 72, 0.38)],
    [(0, 71, 0.25), (0.5, 68, 0.14), (1.0, 64, 0.2), (1.5, 62, 0.37), (3.0, 59, 0.16), (3.5, 56, 0.15)],
    [(0, 57, 2.4)],
]


def point(i, t):
    return 4 * i + Fraction(str(t))


def melody():
    part = []
    for bar, line in enumerate(LINES):
        for j, (k, p, dur) in enumerate(line):
            string = 1 if p >= 71 else 2 if p >= 64 else 3 if p >= 58 else 4
            if (bar, k) == (13, 2):
                string = 1
            if (bar, k) == (14, 3.5):
                string = 1
            assert 0 <= p - OPEN[string - 1] <= 17
            accent = 0.77 if k in (0, 1.5, 3) else 0.62 if j % 2 else 0.65
            if bar < 4:
                accent *= 0.94
            if 8 <= bar < 12:
                accent *= 0.78
            if 16 <= bar < 19:
                accent *= 1.08
            if 12 <= bar < 16 or bar == 20:
                params = dict(source_gain_db=7.8)
                if (bar, k) in [(12, 1.5), (13, 0), (14, 1.5), (15, 0)]:
                    params.update(slide=-2.0, slide_time=0.058)
                if dur >= 1.2:
                    params.update(vibrato=0.076, vibrato_delay=0.23)
                if (bar, k) in [(13, 1.5), (13, 2), (14, 3.5)]:
                    params.update(legato=True, source_gain_db=10.0)
                if bar == 20:
                    params.update(source_gain_db=9.0, damp_strings=(5, 6))
            else:
                params = dict(palm_mute=True, pick_hardness=0.61, source_gain_db=-2.6)
                if k == 0 or bar in (7, 11, 19):
                    params.update(damp_strings=(5, 6))
                if 8 <= bar < 12:
                    params.update(source_gain_db=-6.0)
            n = Note(p, Fraction(str(dur)), accent).param(string=string, **params)
            part.append((point(bar, k), n))
    return place(part, length=84)


def acoustic():
    hits = []
    for i, letter in enumerate(CHART):
        if i < 4 or 8 <= i < 12:
            continue
        grip = SHELLS[letter]
        strokes = [(0.53, 0.36, 0.48), (1.51, 0.59, 0.63), (3.04, 0.47, 0.59)]
        if i in (7, 15, 19):
            strokes = strokes[:2]
        if i == 20:
            strokes = [(0.0, 2.85, 0.61)]
        for t, size, v in strokes:
            stroke = strum(
                grip, size, vel=v, spread=0.034 if i != 20 else 0.083, direction="up" if t == 0.53 else "down"
            )
            hits.append((point(i, t), stroke.param(pick_hardness=0.42, source_gain_db=-2.3 if i < 20 else 0.)))
    for i, line in enumerate(
        [
            [(0, 64, 0.69), (0.78, 67, 0.59), (1.5, 72, 0.87), (2.48, 71, 0.38), (3, 67, 0.76)],
            [(0, 62, 0.68), (0.76, 67, 0.59), (1.5, 71, 0.89), (2.51, 69, 0.29), (3, 67, 0.76)],
            [(0, 69, 1.23), (1.5, 72, 0.41), (2, 76, 0.95), (3, 72, 0.76)],
            [(0, 71, 0.7), (0.75, 68, 0.6), (1.5, 64, 0.57), (2.5, 62, 0.44), (3, 59, 0.34)],
        ],
        8,
    ):
        for j, (t, p, gate) in enumerate(line):
            wire = 1 if p >= 67 else 2 if p >= 62 else 3
            params = dict(string=wire, pick_hardness=0.49, source_gain_db=5.8)
            if gate > 0.8:
                params.update(vibrato=0.04, vibrato_delay=0.16)
            n = Note(p, gate, 0.79 if j in (0, 2) else 0.68).param(**params)
            hits.append((point(i, t), n))
    return place(hits, length=84)


def bass():
    notes = []
    for i, ch in enumerate(CHART):
        if i < 2:
            continue
        base = ROOTS[ch]
        fifth = base + 7
        if i == 20:
            line = [(0, base, 2.75, 0.7)]
        elif i == 7:
            line = [
                (0, 28, 0.66, 0.76),
                (1.0, 35, 0.29, 0.58),
                (1.5, 40, 0.44, 0.73),
                (2.0, 38, 0.31, 0.59),
                (2.5, 35, 0.29, 0.65),
                (3.0, 32, 0.47, 0.74),
                (3.55, 35, 0.27, 0.54),
            ]
        elif i == 19:
            line = [(0, base, 0.47, 0.77), (1.5, fifth, 0.37, 0.68), (3.0, 32, 0.3, 0.76)]
        elif 12 <= i < 16:
            line = [
                (0, base, 1.18, 0.74),
                (1.5, fifth, 0.72, 0.69),
                (2.75, base + 12, 0.28, 0.59),
                (3.5, fifth, 0.37, 0.63),
            ]
        else:
            line = [(0, base, 0.76, 0.71), (1.52, fifth, 0.42, 0.59), (3, base, 0.46, 0.66)]
            if i % 2:
                line.append((3.57, ROOTS[CHART[i + 1]] - 1 if ROOTS[CHART[i + 1]] > 28 else 29, 0.28, 0.54))
        for t, p, size, v in line:
            wire = 4 if p < 33 else 3 if p < 38 else 2 if p < 43 else 1
            technique = "finger" if size > 0.4 else "mute"
            ctl = dict(string=wire, technique=technique)
            if t == 0 and wire != 4:
                ctl.update(damp_strings=(4,))
            notes.append((point(i, t), Note(p, size, v).param(**ctl)))
    return place(notes, length=84)


def build(mode="trio"):
    if mode not in ("trio", "free", "gate", "previous"):
        raise ValueError("unknown NOTES_STREET take")
    ring = 1.0 if mode in ("trio", "free") else 0.0
    model = SingleCoilGuitar.nickel_neck(
        amplified=False, sympathetic=ring, palm_timing="fret" if mode == "previous" else "gate"
    )
    lead = Track("pickup", model, fx=(Cabinet(model="practice", room=0.0),), gain=7.5)(melody())
    music = lead
    if mode == "trio":
        g = SteelGuitar(attack="prepared", sympathetic=1.0, pick_hardness=0.46)
        b = BassGuitar.articulated(tone=0.54, sympathetic=1.0)
        music = lead | Track("acoustic", g, pan=-0.21, gain=-2.0, fx=(Room(decay=0.43, mix=0.095),))(acoustic())
        music = music | Track("bass", b, pan=0.06, gain=-6.0)(bass())
    return Song(
        music,
        title="Side Street",
        key="A minor",
        bpm=110,
        tempo=[
            (0, 106),
            (8, 110),
            (16, 115),
            (28, 111),
            (32, 108),
            (48, 113),
            (60, 110),
            (64, 117),
            (76, 108),
            (79, 99),
            (80, 81),
        ],
        sample_rate=44100,
        seed=626,
        loudness=-22.0,
    )


song = build(os.environ.get("NOTES_STREET", "trio"))
