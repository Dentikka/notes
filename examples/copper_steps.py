"""Copper Steps. A slow sweep answers a melody on the first two strings."""
import os
from fractions import Fraction as Q

from notes import Note, Room, Song, SteelGuitar, Track, place, strum

# Fret shapes low to high. Durations of the sweeps are in milliseconds.
BARS = [
    ("x02210", 76, 175, 6, "1:3 1:5"),
    ("xx3211", 76, 100, -3, "1:3 1:1"),
    ("x32010", 76, 135, 5, "2:3 2:1"),
    ("020100", 71, 225, -4, "2:0 -"),
    ("x02210", 82, 75, 4, "1:3 1:5"),
    ("xx0231", 82, 55, 6, "1:5 1:3"),
    ("320003", 82, 100, -2, "1:1 1:0"),
    ("x32010", 78, 135, 5, "2:3 2:1"),
    ("xx3211", 74, 175, -4, "1:3 1:1"),
    ("x02210", 74, 135, 3, "2:3 2:1"),
    ("020100", 69, 100, -3, "2:0 2:3"),
    ("x02210", 58, 225, 7, ""),
]


def build(shaped):
    guitar = SteelGuitar.concert(body_coupling=(0., 1., 1.), pick_edge=(1., .6),
                                 sympathetic=.3, stereo_width=.82)
    notes, tempo = [], []
    for bar, (shape, bpm, ms, tilt, reply) in enumerate(BARS):
        start = bar*3
        if not tempo or tempo[-1][1] != bpm:
            tempo.append((start, bpm))
        form = [None if f == "x" else int(f) for f in shape]
        power = (.56, .53, .57, .49, .69, .74, .71, .61, .57, .51, .55, .44)[bar]
        sweep = dict(spread=Q(ms*bpm, 60000), accent_db=tilt) if shaped else {}
        notes.append((start, strum(form, 3 if not reply else 1.94, vel=power, stroke="brush", **sweep)))
        if 4 <= bar < 8:
            up = dict(spread=Q(55*bpm, 60000), accent_db=-4.) if shaped else {}
            notes.append((start+Q(3, 2), strum([None]*3+form[-3:], .46, vel=.46, stroke="brush",
                                               direction="up", **up)))
        for j, word in enumerate(reply.split()):
            if word == "-":
                continue
            wire, fret = map(int, word.split(":"))
            key = (64, 59)[wire-1]+fret
            note = Note(key, .85 if reply.endswith("-") else .46, power*(1.12-.13*j)).param(string=wire)
            notes.append((start+2+Q(j, 2), note))
    track = Track("steel", guitar, fx=(Room(decay=.94, mix=.075),))
    return Song(track(place(notes, length=36)), title="Copper Steps", key="A minor", meter="3/4",
                bpm=76, tempo=tempo, sample_rate=44100, seed=716, loudness=-22.)


song = build(os.getenv("NOTES_SWEEP", "1") == "1")
