"""Swifts. Piano caprice in 5/8. All takes share the exact same notes.

NOTES_SWIFTS = room, both, original, contact, return, exercise, control.
The right hand's three repeated notes turn into a two-key flutter.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import Fader, Note, Piano, Room, Song, Track, place

# F-sharp minor. The two sides of the bar last six and four sixteenths.
CHORDS = {
    "f": (42, 49, 57),
    "d": (38, 50, 54),
    "a": (45, 52, 61),
    "e": (40, 52, 56),
    "b": (47, 54, 62),
    "c": (37, 49, 56),
    "g": (44, 52, 59),
    "h": (44, 53, 59),
    "F": (42, 49, 58),
}
BARS = [
    ("f", "69.1 69.1 69.2 73/2 71/3 69/1"),
    ("d", "66/5 64/1 62/2 66/2"),
    ("a", "64.1 64.1 64.2 69/2 73/3 71/1"),
    ("e", "68/6 -/2 64/2"),
    ("b", "71.1 71.1 71.2 74/2 73/3 71/1"),
    ("f", "69/3 68/1 66/2 61/2 66/2"),
    ("h", "68/2 69/1 68/1 65/2 62/2 59/2"),
    ("c", "61.2 61.2 65/2 68/3 -/1"),
    ("a", "73/4 71/1 69/1 76/4"),
    ("g", "71/5 69/1 68/2 64/2"),
    ("f", "69/4 71/1 73/1 78/4"),
    ("d", "76/3 74/1 73/2 69/4"),
    ("b", "71/4 73/1 74/1 78/3 76/1"),
    ("e", "74/2 71/2 68/2 64/2 68/2"),
    ("a", "69/6 73/2 76/2"),
    ("c", "77/3 76/1 73/2 68/2 -/2"),
    ("f", "78/1 80/1 78/1 80/1 78/2 73/2 69/2"),
    ("d", "74/1 76/1 74/1 76/1 74/2 69/3 66/1"),
    ("b", "71/1 73/1 71/1 73/1 71/2 66/2 62/2"),
    ("c", "65/2 68/2 73/2 77/3 -/1"),
    ("f", "81.1 81.1 81.2 85/2 83/3 81/1"),
    ("d", "78/5 76/1 74/2 78/2"),
    ("a", "76.1 76.1 76.2 81/2 85/3 83/1"),
    ("e", "80/4 76/2 71/3 68/1"),
    ("b", "71.1 71.1 71.2 74/2 73/3 71/1"),
    ("f", "69/2 68/2 66/2 61/2 66/2"),
    ("c", "65.1 65.1 65.2 68/2 73/3 71/1"),
    ("F", "70/4 68/2 66/4"),
    ("F", "66.1 66.1 66/6 -/2"),
]
TEMPO = [
    (0, 103),
    (5, 110),
    (12.5, 113),
    (17.5, 105),
    (19, 89),
    (20, 95),
    (25, 99),
    (30, 104),
    (35, 100),
    (38, 89),
    (40, 107),
    (45, 112),
    (50, 116),
    (55, 117),
    (60, 110),
    (65, 103),
    (67.5, 90),
    (69, 75),
    (70, 68),
]
SWELL = (
    0.9,
    0.83,
    0.94,
    0.88,
    1.0,
    0.92,
    0.88,
    0.79,
    0.78,
    0.8,
    0.86,
    0.81,
    0.9,
    0.95,
    1.0,
    1.02,
    0.92,
    0.89,
    0.97,
    1.0,
    1.05,
    1.0,
    1.08,
    0.94,
    0.92,
    0.85,
    0.86,
    0.76,
    0.72,
)


def part():
    keys, pedal = [], []

    def put(t, pitch, gate, touch, gain):
        note = Note(pitch, Fraction(str(round(gate, 5))), float(touch)).param(source_gain_db=gain)
        keys.append((Fraction(str(round(t, 5))), note))

    for i, (ch, line) in enumerate(BARS):
        root, fifth, upper = CHORDS[ch]
        bar = i * 2.5
        w = SWELL[i]
        if i == 28:
            for j, k in enumerate((root, fifth, upper)):
                put(bar + 0.5 + j * 0.034, k, 1.43 - j * 0.04, 0.52 - 0.046 * j, -5.0)
            pedal.extend([(bar + 0.56, 0.93), (bar + 2.17, 0.0)])
        elif 8 <= i <= 15:
            # One rising arpeggio against the right hand's longer breaths.
            put(bar, root, 1.07, 0.53 * w, -5.0)
            put(bar + 0.493, fifth, 0.93, 0.46 * w, -4.0)
            put(bar + 1.009, upper, 0.92, 0.44 * w, -4.0)
            put(bar + 1.522, fifth, 0.57, 0.45 * w, -4.0)
            if i not in (11, 15):
                put(bar + 2.015, upper, 0.37, 0.38 * w, -4.5)
            pedal.extend([(bar + 0.09, 0.95), (bar + 2.33, 0.0)])
        elif i == 27:
            put(bar, root, 2.1, 0.48, -6.0)
            put(bar + 0.55, fifth, 1.6, 0.41, -4.0)
            put(bar + 1.06, upper, 1.19, 0.4, -4.0)
            pedal.extend([(bar + 0.07, 0.86), (bar + 2.4, 0.0)])
        else:
            put(bar, root, 0.67, 0.55 * w, -4.5)
            if i in (0, 2, 4, 16, 17, 18, 24, 26):
                put(bar + 1.48, fifth, 0.48, 0.5 * w, -4.0)
                put(bar + 1.501, upper, 0.4, 0.45 * w, -4.0)
            elif i in (1, 5, 20, 21, 22, 23, 25):
                put(bar + 0.765, fifth, 0.22, 0.46 * w, -4.0)
                put(bar + 1.501, upper, 0.39, 0.5 * w, -3.5)
                put(bar + 2.03, fifth, 0.32, 0.4 * w, -4.0)
            elif i in (3, 7, 19):
                put(bar + 0.82, fifth, 0.49, 0.5 * w, -4.5)
            else:
                put(bar + 1.53, fifth, 0.41, 0.42 * w, -4.0)
            if i in (1, 3, 5, 21, 23):
                pedal.extend([(bar + 0.05, 0.74), (bar + 1.22, 0.0)])
        count = 0
        for word in line.split():
            detached = "." in word
            code, length = word.replace(".", "/").split("/")
            width = int(length)
            if code != "-":
                pitch = int(code)
                base = 0.754 if count in (0, 6) else 0.62 if width == 1 else 0.691
                delay = 0.013 if count % 2 else 0.006
                gate = 0.25 * width * (0.49 if detached else 0.944) - 0.007
                if i == 28 and count == 2:
                    delay = 0.148
                # A slightly late second finger, followed by the longer third stroke.
                if detached and count == 1:
                    delay = 0.019
                put(bar + count * 0.25 + delay, pitch, gate, w * base, -0.4 if pitch > 79 else 0.0)
                if i in (20, 22) and count == 4:
                    put(bar + 1.0, pitch - 12, gate, 0.48, -3.0)
            count += width
        assert count == 10
    return place(keys, length=Fraction(145, 2)), pedal


def exercise(piano):
    # Constant key velocities within each group. Same gates and intervals
    # without pedal, then with pedal and finally on alternating fingers.
    keys = []
    pedal = []
    for group, k in enumerate((57, 67, 57, 67)):
        bar = group * 4
        if group == 2:
            pedal.extend([(8.0, 1.0), (11.45, 0.0)])
        for j, t in enumerate((0.0, 0.42, 0.84, 1.15, 1.46, 1.72, 1.98, 2.2, 2.42, 2.6, 2.78, 2.96)):
            pitch = k + (2 if group == 3 and j % 2 else 0)
            keys.append((bar + Fraction(str(t)), Note(pitch, 0.105 if j >= 4 else 0.18, 0.64)))
    return Song(
        Track("piano", piano, sustain_pedal=pedal)(place(keys, length=16)),
        bpm=98,
        seed=93,
        sample_rate=44100,
        title="Repetition",
        loudness=-23.0,
    )


def build(take):
    if take not in ("room", "both", "original", "contact", "return", "exercise", "control"):
        raise ValueError("unknown NOTES_SWIFTS take")
    action = take in ("room", "both", "exercise")
    instrument = Piano.grand(
        register_model="balanced",
        damper_model="graded",
        key_return=1.0,
        restrike=float(action or take == "contact"),
        repetition_damping=float(action or take == "return"),
    )
    if take in ("exercise", "control"):
        return exercise(instrument)
    fx = ()
    if take == "room":
        ride = Fader(
            points=[
                (0, -0.8),
                (6, 0.5),
                (13, 0.9),
                (19, -1.7),
                (20, -1.1),
                (28, 0.2),
                (35, 1.1),
                (39, -1.2),
                (40, -0.4),
                (46, 0.75),
                (50, 1.25),
                (57, 1.6),
                (62, 0.23),
                (67, -0.76),
                (72, -3.0),
            ]
        )
        fx = (ride, Room(size=0.47, decay=0.81, mix=0.14, damp=0.58))
    keys, pedal = part()
    return Song(
        Track("piano", instrument, fx=fx, sustain_pedal=pedal)(keys),
        tempo=TEMPO,
        bpm=103,
        meter="5/8",
        key="F# minor",
        title="Swifts",
        sample_rate=44100,
        seed=93,
        loudness=-21.8,
    )


song = build(os.environ.get("NOTES_SWIFTS", "room"))
