"""Frost Light. A descending piano figure answered two octaves below."""

import os
from fractions import Fraction as Q

from notes import Note, Piano, Room, Song, Track, place

# Left hand, then melody in eighths. The rest after the bell is intentional.
BARS = [
    ((None, None), [(93, 4), (None, 1), (90, 1)]),
    ((47, 54), [(86, 3), (81, 1), (78, 2)]),
    ((43, 50), [(79, 4), (78, 1), (74, 1)]),
    ((45, 52), [(76, 4), (73, 2)]),
    ((38, 45), [(69, 4), (66, 1), (62, 1)]),
    ((47, 54), [(62, 2), (66, 1), (69, 1), (71, 2)]),
    ((43, 50), [(74, 3), (71, 1), (67, 2)]),
    ((45, 52), [(69, 2), (73, 1), (76, 1), (81, 2)]),
    ((47, 54), [(86, 3), (81, 1), (78, 2)]),
    ((43, 50), [(79, 2), (78, 1), (74, 1), (71, 2)]),
    ((45, 52), [(73, 3), (69, 1), (64, 2)]),
    ((38, 45), [(62, 6)]),
]
LEVELS = (0.47, 0.52, 0.45, 0.41, 0.38, 0.48, 0.56, 0.67, 0.73, 0.58, 0.45, 0.33)
PRESETS = {"base": (0.0, 0.0), "sal": (2.907323, -2.308480), "maps": (1.623540, 2.926262)}


def build(preset):
    notes = []
    pedal = []
    for i, ((root, fifth), line) in enumerate(BARS):
        start = i * 3
        v = LEVELS[i]
        if root is not None:
            notes.append((start + Q(1, 48), Note(root, 2.32, v * 0.86)))
            notes.append((start + Q(25, 48), Note(fifth, 1.77, v * 0.73)))
            if i in (1, 2, 3, 7, 8, 9, 10, 11):
                third = {1: 62, 2: 59, 3: 61, 7: 61, 8: 62, 9: 59, 10: 61, 11: 54}[i]
                notes.append((start + Q(49, 48), Note(third, 1.57, v * 0.72)))
        tick = 0
        for key, width in line:
            if key is not None:
                level = v * (1.0 if tick == 0 else 0.76 if width == 1 else 0.89)
                notes.append((start + Q(tick, 2), Note(key, Q(width, 2) - Q(1, 32), level)))
            tick += width
        assert tick == 6
        if i:
            pedal.extend([(start + 0.06, 0.74), (start + 2.85, 0.0)])
    piano = Piano.grand(
        register_model="balanced",
        damper_model="graded",
        stretch_tuning=1.0,
        unison_motion=1.0,
        touch_voicing=1.0,
        fundamental_loss=PRESETS[preset],
        key_return=1.0,
        restrike=1.0,
        repetition_damping=1.0,
        hammer_reset=0.5,
    )
    music = Track("piano", piano, sustain_pedal=pedal, fx=(Room(decay=1.22, size=0.54, damp=0.56, mix=0.12),))
    return Song(
        music(place(notes, length=36)),
        title="Frost Light",
        meter="3/4",
        key="D major",
        bpm=78,
        seed=851,
        tempo=[(0, 72), (3, 77), (9, 72), (12, 76), (15, 80), (21, 84), (24, 77), (30, 70), (33, 58)],
        sample_rate=44100,
        loudness=-22.0,
    )


song = build(os.getenv("NOTES_FROST", "sal"))
