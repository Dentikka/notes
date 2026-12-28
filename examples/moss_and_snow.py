"""Moss and Snow. A 6/8 folk air shared by cello, fiddle and steel strings."""

import os
from fractions import Fraction

from notes import Cello, Fader, Note, Room, Song, SteelGuitar, Track, Violin, cat, place
from notes.engine.coil import OPEN

GRIPS = {
    "D": ((4, 50), (3, 57), (2, 62), (1, 66)),
    "A": ((5, 45), (4, 52), (3, 57), (2, 61)),
    "Bm": ((5, 47), (4, 54), (3, 59), (2, 62)),
    "G": ((6, 43), (4, 50), (3, 55), (2, 59)),
    "Em": ((6, 40), (4, 52), (3, 55), (2, 59)),
    "Fis": ((6, 42), (4, 50), (3, 57), (2, 62)),
    "As": ((5, 45), (4, 52), (3, 57), (2, 62)),
}
CHART = [
    "D", "A", "Bm", "G", "D", "Fis", "G", "A",
    "Bm", "Fis", "G", "D", "Em", "G", "As", "A",
    "G", "D", "Bm", "Fis", "Em", "G", "As", "A",
    "D", "A", "Bm", "G", "Em", "A", "D", "D",
]
LENGTH = len(CHART) * 3


def guitar():
    events = []
    for i, name in enumerate(CHART):

        def hit(index, tick, length, power, bar=i, chord=name):
            wire, pitch = GRIPS[chord][index]
            assert 0 <= pitch - OPEN[wire - 1] <= 7
            t = 3 * bar + tick * 0.5 + (0.0, 0.014, -0.006, 0.008)[index]
            n = Note(pitch, length, power).param(string=wire, pick_hardness=0.33 if index < 2 else 0.4)
            events.append((Fraction(str(round(t, 4))), n))

        if i == 31:
            for j in range(4):
                hit(j, 0.185 * j, 2.77 - 0.1 * j, 0.59 - 0.06 * j)
            continue
        shape = (0.96, 0.89, 1.0, 0.86)[i % 4]
        hit(0, 0, 1.35, 0.67 * shape)
        if i in (15, 23, 29, 30):
            hit(1, 0.95, 1.58, 0.53)
            hit(2, 1.89, 1.13, 0.51)
            hit(3, 2.94, 0.76, 0.55)
        elif 16 <= i < 24:
            hit(1, 1, 0.62, 0.56)
            hit(2, 2, 0.75, 0.49)
            hit(3, 2.95, 1.14, 0.64)
            hit(0, 3.98, 0.82, 0.59)
            hit(1, 5.0, 0.39, 0.46)
        else:
            hit(1, 1, 1.38, 0.54 * shape)
            hit(2, 2, 0.97, 0.51 * shape)
            hit(3, 3, 1.21, 0.61 * shape)
            if i % 4 != 3:
                hit(2, 4.063, 0.85, 0.43)
                if i not in (7, 11, 27):
                    hit(1, 5, 0.42, 0.41)
    return place(events, length=LENGTH)


def strings():
    cello, violin = [], []

    def phrase(staff, bar, line, v, fall=-4.5):
        seq = []
        tag = f"line-{bar}-{'c' if staff is cello else 'v'}"
        ticks = 0
        for word in line.split():
            note, number = word.lstrip("+").split("/")
            width = int(number)
            power = v * (1.0 if ticks % 6 == 0 else 0.97 if ticks % 6 == 3 else 0.885)
            tone = Note(int(note), Fraction(width, 2), power)
            if word.startswith("+"):
                tone = tone.rebow(brake=0.061, recovery=0.081, residual_db=-11.0)
            seq.append(tone)
            ticks += width
        assert ticks == 12
        legato = cat(seq).slur(tag, transition=0.022, dip_db=2.65, dip_time=0.067)
        staff.append(
            (
                3 * bar,
                legato.bow_dynamics([(0.0, -2.7), (0.24, 0.5), (0.44, 1.75), (0.67, 0.3), (0.84, 1.0), (1.0, fall)]),
            )
        )

    # Cello carries the first two lines alone. Pick up its last interval
    # an octave higher on the fiddle, then finish the question on the A chord.
    phrase(cello, 0, "50/3 54/2 57/1 +61/3 59/1 57/2", 0.63)
    phrase(cello, 2, "54/2 52/1 50/3 +47/4 50/2", 0.61)
    phrase(violin, 4, "62/3 66/2 69/1 +74/3 73/1 69/2", 0.62)
    phrase(violin, 6, "71/2 69/1 67/3 +64/4 61/2", 0.57)
    phrase(violin, 8, "66/2 69/1 71/3 +74/2 73/1 69/2 66/1", 0.67)
    phrase(violin, 10, "67/3 71/2 69/1 +66/5 62/1", 0.62)
    phrase(cello, 12, "52/3 54/1 55/2 +59/2 57/1 55/3", 0.66)
    phrase(cello, 14, "50/2 52/1 57/3 +52/3 49/3", 0.59, -8.0)
    phrase(violin, 16, "71/3 74/2 79/1 +78/3 76/1 74/2", 0.7)
    phrase(cello, 16, "43/6 +50/6", 0.4)
    phrase(violin, 18, "78/2 76/1 74/3 +69/2 66/1 62/3", 0.69)
    phrase(cello, 18, "47/6 +42/6", 0.44)
    phrase(violin, 20, "67/3 69/1 71/2 +74/2 76/1 79/3", 0.72)
    phrase(cello, 20, "40/6 +43/6", 0.43)
    phrase(violin, 22, "81/4 79/1 76/1 +73/5 69/1", 0.69, -7.0)
    phrase(cello, 22, "45/6 +52/6", 0.42, -7.0)
    phrase(cello, 24, "50/3 54/2 57/1 +61/3 59/1 57/2", 0.61)
    phrase(violin, 26, "78/2 76/1 74/3 +71/4 74/2", 0.56)
    phrase(cello, 28, "52/3 55/3 +57/4 49/2", 0.52)
    phrase(violin, 28, "67/3 71/3 +69/4 64/2", 0.51)
    phrase(violin, 30, "66/3 64/2 62/7", 0.49, -15.0)
    phrase(cello, 30, "50/6 +38/6", 0.46, -18.0)
    return place(cello, length=LENGTH), place(violin, length=LENGTH)


def build(*, damp_fiddle=False):
    low, high = strings()
    room = Room(size=0.56, decay=1.28, damp=0.55, mix=0.168)
    arc = Fader(
        points=[
            (0, -1.0),
            (9, 0.5),
            (18, 0.2),
            (26, 1.0),
            (36, 0.3),
            (45, -0.8),
            (48, 0.8),
            (63, 2.0),
            (70, -0.35),
            (72, -1.7),
            (84, 0.12),
            (90, -1.1),
            (96, -5.0),
        ]
    )
    fiddle = Violin.concert(
        vibrato=0.117,
        attack=0.059,
        release=0.28,
        vibrato_rate=5.39,
        vibrato_profile=((0.0, 0.09, 0.93), (0.18, 0.84, 1.0), (0.49, 1.11, 1.0), (0.86, 0.95, 1.0), (1.0, 0.6, 0.91)),
    )
    cello = Cello.stopped(vibrato=0.087, bow_noise=0.019, pressure=0.49, bow_noise_lowpass=4200.0)
    acoustic = SteelGuitar(attack="prepared", pick_hardness=0.37, sympathetic=0.61)
    if damp_fiddle:
        high = high.param(bow_turn_damping=1.)
    music = Track("cello", cello, pan=0.15, gain=-5.4, fx=(arc, room))(low)
    music = music | Track("fiddle", fiddle, pan=-0.16, gain=-5.1, fx=(arc, room))(high)
    music = music | Track("steel", acoustic, pan=0.04, gain=-2.7, fx=(arc, Room(decay=0.84, mix=0.12)))(guitar())
    return Song(
        music,
        bpm=87,
        meter="6/8",
        key="D major",
        seed=922,
        sample_rate=44100,
        tempo=[
            (0, 84),
            (3, 88),
            (12, 91),
            (22, 83),
            (24, 94),
            (33, 90),
            (39, 94),
            (44, 85),
            (46, 76),
            (48, 98),
            (57, 103),
            (65, 97),
            (70, 82),
            (72, 88),
            (80, 86),
            (86, 83),
            (89, 73),
            (90, 68),
            (93, 58),
        ],
        title="Moss and Snow",
        loudness=-21.8,
    )


song = build(damp_fiddle=os.environ.get("NOTES_MOSS_DAMP") == "1")
