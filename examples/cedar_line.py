"""Cedar Line. Use NOTES_CELLO_TABLES for per-string bow_response tables."""
import json
import os
from pathlib import Path

from notes import Cello, Note, Room, Song, Track, cat, place

# Two-bar arcs. Durations in eighths, with a little air before the next bow.
ARCS = [
    ("C", .54, "43/4 46/1 45/1 43/3 38/2"),
    ("G", .58, "46/4 50/2 53/3 51/1 50/1"),
    ("D", .61, "55/4 58/1 57/1 55/3 50/2"),
    ("G", .46, "51/3 50/1 48/2 45/4"),
    ("D", .67, "50/2 55/2 57/2 58/3 60/2"),
    ("A", .76, "62/3 65/1 63/2 62/3 60/2"),
    ("D", .58, "58/4 57/1 55/1 54/3 50/2"),
    ("C", .43, "46/3 45/1 43/8"),
]


def build(tables):
    out = []
    for i, (wire, strength, line) in enumerate(ARCS):
        notes = []
        for word in line.split():
            pitch, width = map(int, word.split("/"))
            notes.append(Note(pitch, width/2, strength*(.87 if width == 1 else 1.)))
        arc = cat(notes).slur(f"cedar-{i}", transition=.052, dip_db=1.8, dip_time=.078)
        arc = arc.bow_dynamics([(0., -1.2), (.33, 1.1), (.6, 1.7), (1., -3.2)])
        if tables:
            arc = arc.param(bow_response=tuple(tuple(row) for row in tables[wire]))
        out.append((6*i, arc.param(bow_end="ring" if i == 7 else "lift")))
    cello = Cello.arco(vibrato=.076, vibrato_wander=1., bow_fluctuation=.7, release=.19)
    track = Track("cello", cello, fx=(Room(decay=1.33, size=.52, damp=.6, mix=.115),))
    return Song(track(place(out, length=48)), title="Cedar Line", key="G minor", meter="3/4", bpm=82,
                sample_rate=44100, seed=291, tempo=[(0, 80), (12, 84), (18, 78), (24, 88), (36, 82), (42, 69)],
                loudness=-22.)


path = os.getenv("NOTES_CELLO_TABLES")
song = build(json.loads(Path(path).read_text(encoding="utf-8")) if path else {})
