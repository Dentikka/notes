"""Faint Lantern. One violin, eight bows, no backing or room processing."""

import os

from notes import Note, Song, Track, Violin, cat, place

# The first and last answers share the little upward sixth.
LINES = [
    (0.38, "D64/3 A73/2 A71/1"),
    (0.43, "A69/2 D68/1 D66/2"),
    (0.48, "D62/2 D66/1 A69/2 A73/1"),
    (0.55, "A71/3 A69/1 D68/1"),
    (0.68, "D64/2 A73/1 E76/2 E78/1"),
    (0.58, "E76/3 A74/1 A73/1 A71/1"),
    (0.44, "D64/3 A73/2 A71/1"),
    (0.36, "A69/5"),
]


def build(entry):
    bows = []
    for i, (vel, code) in enumerate(LINES):
        notes = []
        for j, token in enumerate(code.split()):
            key, width = token[1:].split("/")
            touch = vel if not j else vel * (0.91 if width == "1" else 1.04)
            notes.append(Note(int(key), int(width) / 2, touch).param(violin_string=token[0]))
        line = cat(notes)
        if len(notes) > 1:
            line = line.slur(f"lantern-{i}", transition=0.031, dip_db=1.9, dip_time=0.062)
        line = line.bow_dynamics([(0.0, 0.0), (0.42, 1.15), (0.8, -0.25), (1.0, -2.6)])
        bows.append((3 * i, line))
    source = Violin.concert(
        bow_capture=1.0,
        bow_texture=1.0,
        violin_color=1.0,
        soft_entry=entry,
        vibrato=0.084,
        vibrato_rate=5.52,
        release=0.36,
        vibrato_profile=((0.0, 0.0, 0.92), (0.21, 0.62, 0.97), (0.62, 1.0, 1.02), (1.0, 0.44, 0.95)),
    )
    return Song(
        Track("violin", source)(place(bows, length=24)),
        title="Faint Lantern",
        meter="3/4",
        key="A major",
        bpm=72,
        seed=715,
        sample_rate=44100,
        tempo=[(0, 68), (6, 74), (12, 81), (15, 76), (18, 67), (21, 54)],
        loudness=-23.0,
    )


song = build({"before": 0.0, "after": 1.0}[os.getenv("NOTES_LANTERN", "after")])
