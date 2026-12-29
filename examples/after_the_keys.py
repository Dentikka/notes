"""After the Keys. Piano study with dry rests and staggered pedal releases."""
import json
import os
from dataclasses import replace
from pathlib import Path

from notes import Note, Piano, Song, Track, place
from notes.engine import build_instrument

# The first two chord attacks have space for the damper and board to settle.
CHORDS = [
    (0, (50, 57, 65), .66, .55),
    (2, (48, 55, 64), .72, .46),
    (4, (46, 53, 62), 1.15, .55),
    (6, (45, 52, 61), .82, .42),
    (8, (43, 50, 58), 1.38, .56),
    (10, (46, 53, 65), .90, .60),
    (12, (48, 55, 64), 1.25, .53),
    (14, (45, 52, 61), 1.10, .45),
    (16, (50, 57, 65), .75, .61),
    (18, (48, 55, 64), .78, .51),
    (20, (46, 53, 62), 1.35, .43),
    (22, (38, 53, 62), 1.50, .36),
]


def build(piano, amount, contact=0.):
    events = []
    for beat, keys, gate, power in CHORDS:
        for i, key in enumerate(keys):
            events.append((beat+i*.004, Note(key, gate, power*(.84, .68, 1.)[i])))
    for beat, key, gate, power in [
        (5.5, 65, .33, .38), (7.5, 64, .29, .41), (8, 67, .91, .54), (9, 69, .43, .48),
        (9.5, 70, .41, .47), (10, 74, 1.35, .64), (11.5, 72, .40, .49), (12, 67, .9, .49),
        (13, 65, .43, .43), (13.5, 64, .36, .44), (14, 69, 1.14, .52), (15.5, 67, .35, .38),
    ]:
        events.append((beat+.012, Note(key, gate, power)))
    pedal = [(2.1, 1.), (3, 0.), (4.1, .72), (5.24, 0.), (8.05, .86), (9.75, 0.),
             (10.1, .90), (11.48, 0.), (14.1, .7), (15.2, 0.), (16.1, 1.), (17, 0.),
             (22.1, 1.), (23.67, 0.)]
    part = Track("grand", replace(piano, felt_return=amount, pedal_contact=contact), sustain_pedal=pedal)
    return Song(part(place(events, length=24)), title="After the Keys", key="D minor", bpm=60,
                tempo=[(0, 60), (4, 66), (8, 75), (14, 67), (16, 60), (20, 54)], sample_rate=44100,
                seed=170, loudness=-22.)


path = os.getenv("NOTES_GRAND_BALANCE")
source = build_instrument(json.loads(Path(path).read_text(encoding="utf-8"))) if path else Piano.grand(
    register_model="balanced", damper_model="graded", stereo_width=.85, key_return=.86, ring_method="blocks")
song = build(source, float(os.getenv("NOTES_FELT_RETURN", "1")), float(os.getenv("NOTES_PEDAL_CONTACT", "0")))
