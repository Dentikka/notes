"""Long Current. A cello air with a rising fourth and two contrasting bow contours."""
import json
import os
from pathlib import Path

from notes import Cello, Note, Room, Song, Track, cat, place

# One bow per entry. Dynamics from isolated sustained tones are optional.
STROKES = [
    (0, .56, "45/4"), (2, .61, "50/3 52/1"),
    (4, .69, "53/5 52/1 50/2"),
    (8, .51, "46/4"), (10, .58, "50/2 53/2"),
    (12, .48, "52/6 49/2"),
    (16, .63, "53/4"), (18, .72, "58/3 60/1"),
    (20, .8, "62/4"), (22, .71, "60/1 58/1 57/2"),
    (24, .60, "55/3 53/1"), (26, .53, "52/4"),
    (28, .42, "50/8"),
]


def build(contours):
    events = []
    for beat, power, phrase in STROKES:
        line = [tuple(map(int, token.split("/"))) for token in phrase.split()]
        notes = [Note(key, width/2, power*(.86 if width == 1 else 1.)) for key, width in line]
        stroke = cat(notes).slur(f"current-{beat}", transition=.085, dip_db=1.2, dip_time=.1)
        if contours:
            stroke = stroke.param(**contours[str(line[0][0])])
        events.append((beat, stroke.param(bow_end="ring" if beat == 28 else "lift")))
    cello = Cello.arco(cello_string="auto", relative_strings=True, position_colour=1., register_balance=.66,
                       vibrato_wander=1., bow_asymmetry=1., bow_build=.25, bow_fluctuation=.65, release=.36)
    track = Track("cello", cello, fx=(Room(decay=1.18, size=.52, mix=.095),))
    return Song(track(place(events, length=32)), title="Long Current", key="D minor", bpm=76,
                tempo=[(0, 76), (8, 71), (16, 82), (24, 74), (28, 59)], seed=790, sample_rate=44100, loudness=-22.)


path = os.getenv("NOTES_BOW_CONTOURS")
song = build(json.loads(Path(path).read_text()) if path else {})
