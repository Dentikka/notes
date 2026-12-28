"""Amber Study. One bow per note, with optional per-pitch vibrato controls."""

import json
import os
from pathlib import Path

from notes import Note, Room, Song, Track, Violin, place

# Quarter-note start, key, gate and bow strength. The long tones in
# the first four bars return an octave higher, then settle back to G.
LINE = [
    (0, 67, 2.77, 0.54),
    (3, 71, 1.35, 0.49),
    (4.5, 69, 0.42, 0.42),
    (5, 67, 0.84, 0.43),
    (6, 62, 1.91, 0.48),
    (8, 64, 0.85, 0.39),
    (9, 66, 2.4, 0.51),
    (12, 67, 1.42, 0.51),
    (13.5, 71, 1.36, 0.52),
    (15, 74, 1.87, 0.57),
    (17, 76, 0.84, 0.51),
    (18, 79, 2.81, 0.68),
    (21, 78, 1.32, 0.56),
    (22.5, 76, 0.41, 0.42),
    (23, 74, 0.86, 0.46),
    (24, 71, 1.82, 0.50),
    (26, 69, 0.79, 0.42),
    (27, 67, 2.36, 0.44),
    (30, 64, 1.38, 0.41),
    (31.5, 62, 1.33, 0.38),
    (33, 67, 2.64, 0.36),
]


def build(bank=None, mode="fitted"):
    if mode not in ("plain", "previous", "fitted"):
        raise ValueError(mode)
    profile = (
        ((0.0, 0.0, 0.92), (0.42, 1.0, 1.0), (0.78, 0.89, 1.0), (1.0, 0.28, 0.94)) if bank is None else bank["profile"]
    )
    violin = Violin.concert(
        bow_texture=0.83, bow_capture=1.0, vibrato_wander=1.0, vibrato_profile=profile, vibrato=0.16
    )
    events = []
    for beat, key, gate, vel in LINE:
        note = Note(key, gate, vel)
        if bank is not None:
            params = dict(bank["keys"][str(key)])
            previous = params.pop("previous")
            params["vibrato_colour"] = {"plain": 0.0, "previous": previous, "fitted": params["vibrato_colour"]}[mode]
            note = note.param(**params)
        note = note.bow_dynamics([(0.0, -0.7), (0.50, 1.35), (0.8, 0.3), (1.0, -2.8)])
        events.append((beat, note))
    part = Track("violin", violin, fx=(Room(decay=1.05, mix=0.071),))(place(events, length=36))
    return Song(
        part,
        title="Amber Study",
        key="G major",
        meter="3/4",
        sample_rate=44100,
        bpm=72,
        seed=283,
        loudness=-22.0,
        tempo=[(0, 68), (6, 70), (12, 77), (18, 72), (24, 68), (30, 63), (33, 57)],
    )


source = os.getenv("NOTES_AMBER_BANK")
song = build(
    json.loads(Path(source).read_text(encoding="utf-8")) if source else None, os.getenv("NOTES_AMBER", "fitted")
)
