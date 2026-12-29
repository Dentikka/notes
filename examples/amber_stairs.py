"""Amber Stairs. A first-string study over a descending thumb line."""
import json
import os
from fractions import Fraction as Q
from pathlib import Path

from notes import Note, Room, Song, SteelGuitar, Track, place

# Bass string, bass pitch, inner voice, hammer destination, answer, touch.
BARS = [
    (5, 45, 52, 69, (72, 71), .63),
    (6, 43, 52, 72, (71, 67), .57),
    (6, 41, 53, 69, (67, 65), .53),
    (6, 40, 52, 68, (71,), .46),
    (5, 45, 52, 76, (72, 71), .74),
    (6, 41, 53, 77, (76, 72), .78),
    (6, 40, 52, 71, (69, 68), .61),
    (5, 45, 52, 69, (), .48),
]


def build(level=None, response=()):
    line = []
    for i, (wire, bass, inside, goal, answer, power) in enumerate(BARS):
        t = 3*i
        line.append((t, Note(bass, 2.64, power*.77).param(string=wire)))
        line.append((t+1, Note(inside, 1.48, power*.57).param(string=4)))
        # The finger lands on the second sixteenth. Keep the two
        # velocities equal so the profile alone sets their level ratio.
        line.append((t+Q(1, 16), Note(goal-1, Q(3, 16), power).param(string=1, pick_hardness=.44)))
        length = 1.18 if answer else 2.73
        line.append((t+Q(1, 4), Note(goal, length, power).param(string=1, legato=True)))
        for j, key in enumerate(answer):
            width = 1.32 if len(answer) == 1 else .46 if j == 0 else .86
            line.append((t+1.5+j*.5, Note(key, width, power*(.9-.12*j)).param(string=1, pick_hardness=.44)))
    guitar = SteelGuitar.concert(hammer_on_db=level, hammer_response=response, body_coupling=(0., 1., 1.),
                                 sympathetic=.28, stereo_width=1.4, peak_softening=1., pick_edge=(0., .8))
    track = Track("acoustic", guitar, fx=(Room(decay=.86, mix=.08),))
    return Song(track(place(line, length=24)), title="Amber Stairs", key="A minor", bpm=86, meter="3/4",
                tempo=[(0, 86), (9, 78), (12, 92), (18, 83), (21, 64)], seed=481, sample_rate=44100, loudness=-22.)


setting = os.getenv("NOTES_HAMMER_DB")
path = os.getenv("NOTES_HAMMER_RESPONSE")
song = build(float(setting) if setting else None, json.loads(Path(path).read_text()) if path else ())
