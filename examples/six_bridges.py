"""Six Bridges. A fingerstyle miniature passing a half-step between strings."""
import json
import os
from pathlib import Path

from notes import Note, Room, Song, SteelGuitar, Track, place
from notes.engine import build_instrument

# Landing string, landing pitch, supporting voices, answering notes and accent.
# Each supporting voice occupies a different string from the melody.
BARS = [
    (6, 41, ((4, 53), (3, 57)), ((2, 60), (1, 65)), .62),
    (5, 48, ((4, 52), (3, 55)), ((2, 60), (1, 64)), .57),
    (4, 53, ((5, 50), (3, 57)), ((2, 62), (1, 65)), .68),
    (3, 56, ((6, 40), (4, 52)), ((2, 59), (1, 64)), .51),
    (2, 60, ((5, 45), (4, 52)), ((1, 69), (1, 67)), .64),
    (1, 65, ((6, 41), (4, 53)), ((2, 60), (3, 57)), .73),
    (1, 69, ((5, 50), (3, 57)), ((1, 72), (1, 71)), .76),
    (2, 64, ((6, 40), (3, 56)), ((1, 68), (2, 59)), .55),
    (3, 57, ((5, 45), (4, 52)), ((1, 64), (2, 60)), .55),
    (4, 53, ((6, 41), (3, 57)), ((2, 60), (1, 65)), .48),
    (5, 47, ((6, 40), (3, 56)), ((2, 62), (2, 59)), .47),
    (3, 57, ((5, 45), (4, 52)), ((2, 60), (1, 64)), .39),
]


def build(profile=None):
    events = []
    for i, (wire, key, chord, reply, power) in enumerate(BARS):
        start = i*3
        events.append((start, Note(key-1, .2, power).param(string=wire, pick_hardness=.44)))
        events.append((start+.2, Note(key, 2.67, power).param(string=wire, legato=True)))
        for j, (string, pitch) in enumerate(chord):
            events.append((start+.52+j*.48, Note(pitch, 1.86-j*.44, power*.66).param(string=string)))
        for j, (string, pitch) in enumerate(reply):
            length = .48 if j == 0 and reply[1][0] == string else 1.44-j*.5
            events.append((start+1.5+j*.5, Note(pitch, length, power*(.95-.17*j)).param(string=string)))
    guitar = build_instrument(profile) if profile else SteelGuitar.concert(
        body_coupling=(0., 1., 1.), sympathetic=.28, stereo_width=1.4, peak_softening=1., pick_edge=(0., .8))
    track = Track("acoustic", guitar, fx=(Room(decay=.86, mix=.08),))
    return Song(track(place(events, length=36)), title="Six Bridges", key="A minor", bpm=90, meter="6/8",
                tempo=[(0, 90), (9, 82), (12, 96), (18, 99), (24, 88), (30, 78), (33, 59)],
                seed=481, sample_rate=44100, loudness=-22.)


path = os.getenv("NOTES_HAMMER_PROFILE")
song = build(json.loads(Path(path).read_text()) if path else None)
