"""Glass Orchard. A solo violin sarabande with separate bow entries."""
import os
from fractions import Fraction as Q

from notes import Note, Room, Song, Track, Violin, place

# Eighth-note units, MIDI pitch and attack strength.
BARS = [
    [(3, 62, .46), (1, 65, .56), (2, 69, .62)],
    [(4, 70, .69), (1, 69, .52), (1, 67, .46)],
    [(2, 65, .51), (3, 64, .62), (1, 60, .4)],
    [(5, 62, .44)],
    [(3, 69, .60), (1, 72, .68), (2, 77, .77)],
    [(4, 79, .84), (1, 77, .67), (1, 76, .64)],
    [(2, 74, .64), (3, 73, .71), (1, 69, .54)],
    [(5, 74, .61)],
    [(3, 70, .56), (1, 69, .48), (2, 65, .52)],
    [(2, 67, .49), (3, 64, .56), (1, 61, .44)],
    [(6, 62, .39)],
]


def build(pressure=1.):
    events = []
    for i, bar in enumerate(BARS):
        tick = 0
        for width, key, power in bar:
            note = Note(key, Q(width, 2)-Q(1, 16), power)
            wire = "G" if key < 62 else "D" if key < 69 else "A" if key < 76 else "E"
            events.append((3*i+Q(tick, 2), note.param(violin_string=wire)))
            tick += width
    violin = Violin.concert(bow_capture=1., bow_texture=1., violin_color=1., pressure_rise=pressure,
                            open_vibrato=.1, vibrato=.13, vibrato_rate=5.25, vibrato_wander=1.,
                            bow_fluctuation=.8, finger_drift=.85, bow_swell=.85)
    music = Track("solo", violin, fx=(Room(decay=1.04, mix=.08),))(place(events, length=33))
    return Song(music, title="Glass Orchard", key="D minor", meter="3/4", bpm=73, seed=706,
                tempo=[(0, 73), (9, 68), (12, 78), (21, 71), (27, 66), (30, 55)],
                sample_rate=44100, loudness=-22.)


song = build(float(os.getenv("NOTES_VIOLIN_PRESSURE", "1")))
