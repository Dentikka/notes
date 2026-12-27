"""Copper Tickets. A piano tango in G minor, with matched keyboard takes.

NOTES_TICKETS = stage, dry, strings, previous, no_pedal, study or old_study.
All attacks, note-offs, velocities and tempo changes are fixed in the score.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import Fader, Note, Piano, Room, Song, Track, place

# Durations in sixteenths. Dot = detached, > = accent, dash = rest.
# The opening knock moves from D to G. In the middle eight it passes
# to the left hand under a long, rising line in the relative major.
BARS = [
    ((43, 50, 58), "74.>:2 74.:1 -:1 70:2 69:2 67>:5 -:1 62:2"),
    ((39, 51, 58), "67:3 70.:1 74:5 72:1 70:2 67.:2 -:2"),
    ((45, 51, 60), "-:2 72.>:2 72.:1 70:1 69:3 67:1 66:2 67:4"),
    ((38, 54, 60), "69:5 66:1 62.:2 -:4 69.:2 72.:2"),
    ((43, 50, 58), "74.>:2 74.:1 -:1 70:2 69:2 67>:4 69:2 70:2"),
    ((41, 53, 57), "72:3 70:1 69:2 65:3 69:1 72:2 77:4"),
    ((39, 51, 55), "79:5 77:1 75:2 74:4 70:2 67:2"),
    ((38, 54, 60), "69.:2 70.:2 72:2 75:2 74:5 -:3"),
    ((46, 53, 62), "-:2 65:2 70:6 72:2 74:4"),
    ((41, 53, 57), "77:8 72:2 69:2 65:2 67:2"),
    ((43, 50, 58), "70:6 69:1 70:1 74:5 72:1 70:2"),
    ((36, 51, 58), "75:8 74:3 72:1 67:4"),
    ((39, 51, 58), "-:2 70:2 75:6 77:2 79:4"),
    ((46, 53, 62), "82>:5 81:1 77:2 74:4 77:2 82:2"),
    ((45, 51, 60), "84:4 82:2 81:2 79:3 75:1 72:2 69:2"),
    ((38, 54, 60), "66:2 69:2 72:2 75:2 78>:5 -:3"),
    ((43, 50, 58), "86.>:2 86.:1 -:1 82:2 81:2 79>:5 -:1 74:2"),
    ((39, 51, 58), "79:3 82.:1 86:4 91:3 89:1 87:2 86:2"),
    ((45, 51, 60), "84.>:2 84.:1 82:1 81:2 79:2 75:3 72:1 69:2 67:2"),
    ((38, 54, 60), "66:4 69:2 72:2 74:4 -:4"),
    ((43, 50, 58), "74.:2 74.:1 -:1 70:2 69:2 67:6 62:2"),
    ((36, 51, 58), "63:5 67:1 72:4 70:2 67:4"),
    ((38, 54, 60), "69.:2 70.:2 72:2 66:2 69:4 62:2 -:2"),
    ((31, 50, 58), "67>:10 -:2 79.:2 -:2"),
]
TEMPO = [
    (0, 111),
    (8, 115),
    (14, 109),
    (16, 116),
    (24, 119),
    (29, 106),
    (31, 91),
    (32, 103),
    (36, 109),
    (44, 104),
    (48, 112),
    (52, 117),
    (56, 121),
    (61, 111),
    (63, 90),
    (64, 118),
    (68, 120),
    (74, 115),
    (78, 98),
    (80, 105),
    (84, 102),
    (88, 96),
    (90, 86),
    (91, 75),
    (92, 68),
    (95, 57),
]
WEIGHT = (
    0.91,
    0.92,
    1.0,
    0.86,
    0.99,
    1.0,
    1.09,
    0.98,
    0.79,
    0.86,
    0.92,
    0.89,
    0.98,
    1.04,
    1.07,
    1.12,
    1.03,
    1.04,
    1.08,
    0.94,
    0.77,
    0.81,
    0.9,
    0.83,
)


def phrase():
    events, pedal = [], []

    def key(beat, pitch, dur, vel, gain=0.0):
        note = Note(pitch, Fraction(str(round(dur, 5))), vel).param(source_gain_db=gain)
        events.append((Fraction(str(round(beat, 5))), note))

    for i, ((root, fifth, top), line) in enumerate(BARS):
        bar = 4 * i
        w = WEIGHT[i]
        # Bass and inner voices. The short 3+3+2 pattern opens up for
        # the cantabile section, then vanishes before the high return.
        if i == 23:
            for j, p in enumerate((root, 43, fifth, top)):
                key(bar + j * 0.043, p, 2.2 - j * 0.043, (0.55, 0.45, 0.4, 0.46)[j], -7.0)
            key(bar + 3.0, 43, 0.17, 0.55, -4.0)
            key(bar + 3.028, 58, 0.12, 0.48, -5.0)
        elif 8 <= i <= 14:
            key(bar, root, 1.33, 0.5 * w, -5.0)
            key(bar + 0.52, fifth, 1.24, 0.39 * w, -4.0)
            key(bar + 1.01, top, 0.82, 0.46 * w, -4.0)
            key(bar + 2.0, fifth, 0.33, 0.51 * w, -4.0)
            key(bar + 2.49, fifth, 0.16, 0.41 * w, -5.0)
            if i != 14:
                key(bar + 3.03, top, 0.78, 0.39 * w, -5.0)
        elif i in (3, 7, 15, 19, 22):
            key(bar, root, 0.39, 0.61 * w, -4.0)
            key(bar + 0.75, root + 12, 0.21, 0.46 * w, -6.0)
            if i != 19:
                key(bar + 1.49, fifth, 0.32, 0.5 * w, -5.0)
                key(bar + 1.52, top, 0.29, 0.45 * w, -4.0)
            key(bar + 2.0, root, 1.02 if i != 3 else 0.25, 0.56 * w, -4.0)
        else:
            key(bar, root, 0.55, 0.57 * w, -5.0)
            if i not in (0, 20):
                key(bar + 0.78, fifth, 0.21, 0.41 * w, -5.0)
            key(bar + 1.485, fifth, 0.32, 0.57 * w, -4.0)
            key(bar + 1.506, top, 0.28, 0.52 * w, -3.0)
            if i in (4, 5, 6, 16, 17, 18):
                key(bar + 2.29, root + 12, 0.19, 0.44 * w, -6.0)
            if i != 2:
                key(bar + 3.0, root, 0.36 if i not in (1, 21) else 0.72, 0.53 * w, -5.0)
                if i in (4, 6, 16, 18):
                    key(bar + 3.019, fifth, 0.35, 0.39 * w, -6.0)
        pos = 0
        for token in line.split():
            code, duration = token.split(":")
            ticks = int(duration)
            if code != "-":
                pitch = int(code.rstrip(".>"))
                late = (0.016 if pos % 4 else 0.008) + (0.014 if 8 <= i <= 14 else 0.0)
                if i == 23 and not pos:
                    late = 0.182
                vel = (
                    0.67
                    + (0.068 if ">" in code else 0.0)
                    + (0.035 if pos in (0, 6, 12) else 0.0)
                    - (0.075 if ticks == 1 else 0.0)
                    - (0.045 if i == 23 and pos else 0.0)
                ) * w
                gate = ticks / 4 * (0.45 if "." in code else 0.98) - 0.008
                key(bar + pos / 4 + late, pitch, gate, vel, 0.6 if pitch < 80 else -0.3)
                # Occasional lower sixth or octave at the crest.
                if (i, pos) in ((6, 0), (13, 0), (14, 0), (15, 8), (16, 0), (17, 8), (18, 0)):
                    key(bar + pos / 4 + 0.002, pitch - 12, gate * 0.82, 0.51 * w, -2.5)
            pos += ticks
        assert pos == 16, (i, pos)
        if 8 <= i <= 14:
            pedal.extend([(bar + 0.085, 0.94), (bar + 1.94, 0.0), (bar + 2.84, 0.77), (bar + 3.88, 0.0)])
        elif i in (1, 5, 6, 17, 21):
            pedal.extend([(bar + 0.09, 0.85), (bar + 1.45, 0.0)])
        elif i in (7, 15, 19, 23):
            pedal.extend([(bar + (0.11 if i == 23 else 2.06), 1.0), (bar + (2.53 if i == 23 else 3.08), 0.0)])
    return place(events, length=96), pedal


def build(mode="stage"):
    if mode not in ("stage", "dry", "strings", "previous", "no_pedal", "study", "old_study"):
        raise ValueError("unknown NOTES_TICKETS version")
    old = mode in ("previous", "old_study")
    piano = Piano.grand(
        register_model="balanced",
        damper_model="felt" if old else "graded",
        key_return=0.0 if old or mode == "strings" else 1.0,
    )
    if mode in ("study", "old_study"):
        # Short/long pairs at the same touch, then a short repeated-key phrase.
        ev = []
        for i, k in enumerate((38, 57, 74, 91)):
            ev.extend([(i * 4, Note(k, 0.14, 0.65)), (i * 4 + 1.5, Note(k, 1.28, 0.65))])
        for beat, gate, vel in [(16.0, 0.23, 0.7), (16.5, 0.1, 0.54), (16.75, 0.11, 0.5), (17.0, 0.62, 0.65)]:
            ev.append((beat, Note(62, gate, vel)))
        return Song(
            Track("piano", piano)(place(ev, length=18)),
            bpm=65,
            seed=143,
            title="Short and long",
            sample_rate=44100,
            loudness=-23.0,
        )
    music, pedal = phrase()
    fx = ()
    if mode == "stage":
        fx = (
            Fader(
                points=[
                    (0, -0.8),
                    (9, 0.5),
                    (14, -0.4),
                    (16, 0.0),
                    (26, 1.0),
                    (31, -1.7),
                    (32, -1.2),
                    (49, 0.15),
                    (60, 1.0),
                    (64, 0.65),
                    (75, 0.3),
                    (79, -1.6),
                    (80, -1.9),
                    (89, -0.7),
                    (94, -2.8),
                ]
            ),
            Room(size=0.46, decay=0.83, damp=0.51, mix=0.136),
        )
    track = Track("piano", piano, sustain_pedal=() if mode == "no_pedal" else pedal, fx=fx)
    return Song(
        track(music),
        tempo=TEMPO,
        bpm=111,
        key="G minor",
        meter="4/4",
        sample_rate=44100,
        seed=143,
        title="Copper Tickets",
        loudness=-21.8,
    )


song = build(os.environ.get("NOTES_TICKETS", "stage"))
