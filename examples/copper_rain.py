"""Copper Rain. A D minor study of touch in compound time."""
import json
import os
from pathlib import Path

from notes import Note, Piano, Song, Track, place

# Bass, open inner tenth, peak velocity, melody in eighths.
BARS = [
    (26, 41, .32, "45/3 50/2 52/1"),
    (34, 50, .41, "53/3 52/1 50/2"),
    (31, 46, .46, "46/2 50/1 57/2 55/1"),
    (33, 49, .38, "52/4 49/1 52/1"),
    (38, 53, .58, "57/3 62/2 64/1"),
    (34, 50, .68, "65/3 64/1 62/2"),
    (31, 46, .81, "58/2 62/1 69/2 67/1"),
    (33, 49, .86, "64/2 67/1 65/1 64/1 61/1"),
    (34, 50, .73, "62/3 57/2 58/1"),
    (31, 46, .54, "55/3 53/2 50/1"),
    (33, 49, .44, "52/3 57/2 55/1"),
    (26, 41, .30, "53/2 52/1 50/3"),
]


def build(colour, profile=()):
    notes, pedal = [], []
    for bar, (bass, inner, power, line) in enumerate(BARS):
        start = 3*bar
        pedal.extend([(start+.07, .88), (start+2.94, 0.)])
        for beat, key, scale in [(0, bass, .66), (.51, bass+7, .49), (1.01, inner, .54)]:
            notes.append((start+beat, Note(key, .85, power*scale)))
        if 4 <= bar <= 9:
            notes.append((start+1.53, Note(bass+12, 1.24, power*.62)))
        pos = 0
        for word in line.split():
            key, length = map(int, word.split("/"))
            accent = 1. if pos == 0 else .96 if pos == 3 else .83
            notes.append((start+pos/2+.021, Note(key, length/2-.046, power*accent)))
            pos += length
        assert pos == 6

    piano = Piano.grand(register_model="balanced", damper_model="graded", stretch_tuning=1., unison_motion=1.,
                        key_return=.86, restrike=1., repetition_damping=1., touch_voicing=1., felt_colour=colour,
                        fundamental_loss=(2.907323, -2.30848), stereo_width=.85, ring_method="blocks",
                        colour_profile=profile)
    track = Track("grand", piano, sustain_pedal=pedal)
    return Song(track(place(notes, length=36)), title="Copper Rain", key="D minor", meter="6/8", bpm=81,
                tempo=[(0, 81), (9, 75), (12, 87), (18, 93), (24, 83), (30, 71), (33, 55)],
                seed=182, sample_rate=44100, loudness=-22.)


path = os.getenv("NOTES_COLOUR_PROFILE")
song = build(float(os.getenv("NOTES_FELT_COLOUR", "1")), json.loads(Path(path).read_text()) if path else ())
