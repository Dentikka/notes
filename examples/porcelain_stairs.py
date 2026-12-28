"""Porcelain Stairs. Exposed treble echo, dry grand, no sustain pedal."""

import os

from notes import Note, Piano, Song, Track, place


def build(board):
    piano = Piano.grand(
        register_model="balanced",
        damper_model="graded",
        stretch_tuning=1.0,
        unison_motion=1.0,
        touch_voicing=1.0,
        fundamental_loss=(2.907323, -2.30848),
        treble_board=board,
    )
    # A descending answer moves into the range with dampers.
    notes = [
        (0, 103, 1.15, 0.55),
        (1.5, 100, 0.35, 0.39),
        (2, 105, 0.78, 0.49),
        (3, 107, 0.89, 0.52),
        (4, 103, 0.41, 0.40),
        (4.5, 100, 0.43, 0.35),
        (5, 98, 0.83, 0.39),
        (6, 96, 1.25, 0.48),
        (7.5, 93, 0.38, 0.32),
        (8, 98, 0.84, 0.40),
        (9, 100, 0.85, 0.46),
        (10, 96, 0.41, 0.36),
        (10.5, 93, 0.40, 0.30),
        (11, 91, 0.86, 0.32),
        (12, 88, 1.35, 0.37),
        (13.5, 86, 0.40, 0.29),
        (14, 81, 0.94, 0.31),
        (15, 79, 2.4, 0.30),
        (15.04, 84, 2.35, 0.33),
        (16, 96, 1.3, 0.26),
    ]
    part = place([(t, Note(key, gate, vel)) for t, key, gate, vel in notes], length=18)
    return Song(
        Track("piano", piano)(part),
        title="Porcelain Stairs",
        meter="3/4",
        key="C major",
        bpm=90,
        tempo=[(0, 90), (6, 94), (12, 86), (15, 74)],
        seed=908,
        sample_rate=44100,
        loudness=-27.0,
    )


song = build({"before": 0.0, "after": 1.0}[os.getenv("NOTES_PORCELAIN", "after")])
