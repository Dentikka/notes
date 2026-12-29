"""Same Sky. A G passes between strings before the pitch moves."""
import json
import os
from pathlib import Path

from notes import Cello, Note, Room, Song, Track, cat, place

# Letter = physical string, number = MIDI pitch. Lengths in eighths.
BOWS = (
    (0, .56, "C43/4 G43/4"),
    (4, .49, "G46/2 G45/1 G43/1 C38/3"),
    (8, .57, "G46/3 G48/1 D50/2 D53/2"),
    (12, .62, "D55/4 D53/1 D50/2"),
    (16, .51, "D57/3 A57/2 A58/1 A60/2"),
    (20, .66, "A62/3 A60/1 A58/2 D58/2"),
    (24, .71, "D57/1 D55/1 D53/2 G50/2 G48/1"),
    (28, .52, "G46/3 G45/1 C45/2 C38/2"),
    (32, .61, "G43/4 C43/4"),
    (36, .44, "C46/2 C45/1 C43/5"),
)


def build(tables, tuning=(), depth=1., asymmetry=0., bow_build=0.):
    out = []
    for beat, velocity, line in BOWS:
        notes = []
        for word in line.split():
            pitch, width = map(int, word[1:].split("/"))
            note = Note(pitch, width/2, velocity*(.83 if width == 1 else 1.))
            notes.append(note.param(cello_string=word[0]))
        arc = cat(notes).slur(f"sky-{beat}", transition=.08, dip_db=1.5, dip_time=.11)
        arc = arc.bow_dynamics([(0., -1.), (.38, 1.1), (.70, .55), (1., -2.7)])
        out.append((beat, arc.param(bow_end="ring" if beat == 36 else "lift")))
    cello = Cello.arco(cello_string="auto", relative_strings=True, position_colour=1., string_responses=tables,
                       vibrato=.067, vibrato_wander=1., bow_fluctuation=.65, release=.23,
                       open_tuning=tuning, open_vibrato=depth, bow_asymmetry=asymmetry, bow_build=bow_build)
    track = Track("cello", cello, fx=(Room(decay=1.32, size=.52, damp=.62, mix=.095),))
    return Song(track(place(out, length=40)), title="Same Sky", key="G minor", bpm=74,
                sample_rate=44100, seed=613, tempo=[(0, 74), (8, 83), (16, 79), (20, 86), (28, 81), (32, 70), (36, 64)],
                loudness=-22.)


path = os.getenv("NOTES_CELLO_TABLES")
profile = os.getenv("NOTES_OPEN_TUNING")
song = build(json.loads(Path(path).read_text(encoding="utf-8")) if path else {},
             json.loads(Path(profile).read_text(encoding="utf-8")) if profile else (),
             float(os.getenv("NOTES_OPEN_VIBRATO", "1")), float(os.getenv("NOTES_CELLO_ASYMMETRY", "0")),
             float(os.getenv("NOTES_CELLO_BUILD", "0")))
