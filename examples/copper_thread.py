"""Copper Thread, a solo violin study in D minor. Set NOTES_BOW_TABLE to a fitted JSON table."""
import json
import os
from pathlib import Path

from notes import Note, Room, Song, Track, Violin, cat, place

# Pairs of bars, each played on a single bow with a measured lift between phrases.
LINES = [
    (0, .54, "69/5 70/1 74/4 72/1"),
    (6, .48, "69/3 67/1 65/2 64/4"),
    (12, .58, "62/3 65/1 69/2 72/3 70/1 69/1"),
    (18, .46, "67/4 64/2 61/4"),
    (24, .69, "69/3 70/1 74/2 77/4 76/1"),
    (30, .76, "74/2 76/1 77/1 81/4 79/2 77/1"),
    (36, .59, "76/3 74/1 72/2 69/3 73/2"),
    (42, .45, "74/6 69/2 62/4"),
]


def build(rows=()):
    violin = Violin.concert(bow_texture=.83, bow_capture=1., vibrato_wander=1., bow_fluctuation=1.,
                            bow_response=rows, vibrato=.121, vibrato_rate=5.52, soft_entry=1.)
    events = []
    for beat, velocity, line in LINES:
        notes = []
        for word in line.split():
            pitch, width = map(int, word.split('/'))
            notes.append(Note(pitch, width/2, velocity * (.85 if width == 1 else 1.)))
        phrase = cat(notes).slur(f"arc-{beat}", transition=.048, dip_db=1.6, dip_time=.082)
        events.append((beat, phrase.bow_dynamics([(0., -1.7), (.38, 1.6), (.72, .6), (1., -3.4)])))
    track = Track("violin", violin, fx=(Room(decay=1.36, size=.52, damp=.62, mix=.12),))
    return Song(track(place(events, length=48)), title="Copper Thread", meter="3/4", key="D minor",
                bpm=86, tempo=[(0, 83), (12, 88), (18, 82), (24, 91), (36, 84), (42, 72), (46, 61)],
                sample_rate=44100, seed=904, loudness=-22.)


path = os.getenv("NOTES_BOW_TABLE")
song = build(json.loads(Path(path).read_text(encoding="utf-8")) if path else ())
