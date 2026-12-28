"""After Rain. Open strings and a two-voice answer on one electric guitar."""

import os
from fractions import Fraction as Q

from notes import Cabinet, Note, Room, SingleCoilGuitar, Song, Track, place

# Each bar starts with a ringing bass. Pairs are half-beat offset and MIDI pitch.
BARS = [
    (6, 40, [(3, 59), (4, 67), (6, 66), (7, 62)]),
    (5, 48, [(1, 55), (3, 59), (4, 64), (6, 67)]),
    (4, 50, [(2, 57), (3, 62), (4, 66), (6, 69), (7, 67)]),
    (6, 43, [(0, 67), (3, 62), (4, 59), (6, 55)]),
    (5, 45, [(1, 57), (2, 60), (3, 64), (4, 69), (6, 71), (7, 72)]),
    (4, 52, [(0, 71), (3, 67), (4, 64), (6, 62)]),
    (5, 47, [(1, 54), (2, 59), (3, 63), (4, 66), (6, 63), (7, 59)]),
    (6, 40, [(1, 55), (2, 59), (3, 64)]),
]


def guitar():
    notes = []
    for bar, (wire, bass, line) in enumerate(BARS):
        start = bar * 4
        accent = (0.94, 0.92, 1.0, 0.87, 1.12, 1.06, 0.93, 0.84)[bar]
        root = Note(bass, Q(63, 16), 0.76 * accent).param(string=wire, pick_hardness=0.52)
        notes.append((start, root))
        for tick, key in line:
            string = 1 if key >= 64 else 2 if key >= 59 else 3 if key >= 55 else 4
            assert string != wire
            length = min(8 - tick, 6 if bar == 7 else 3)
            level = 0.68 if tick in (0, 4) else 0.55 if tick % 2 else 0.62
            upper = Note(key, Q(length, 2) - Q(1, 24), level * accent)
            notes.append((start + Q(tick, 2) + Q(1, 64), upper.param(string=string, pick_hardness=0.42)))
    source = SingleCoilGuitar.dual_pick(
        amplified=False,
        pick_softness=1.0,
        pick_focus=1.0,
        length_loss=1.0,
        wire_dispersion=1.0,
        wound_loss=float(os.getenv("NOTES_RAIN_WOUND", "1")),
        pick_return=0.24,
    )
    fx = (Cabinet(model="stack_mic", tone=0.4, room=0.0), Room(size=0.53, decay=0.96, mix=0.092))
    return Track("electric", source, fx=fx)(place(notes, length=32))


song = Song(
    guitar(),
    title="After Rain",
    bpm=82,
    key="E minor",
    sample_rate=44100,
    seed=713,
    loudness=-21.8,
    tempo=[(0, 78), (4, 82), (12, 79), (16, 86), (24, 80), (27, 73), (28, 68)],
)
