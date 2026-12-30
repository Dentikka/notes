"""Slow Tide. Unaccompanied electric guitar, slow bends across long landing notes."""
import json
import os
from pathlib import Path

from notes import FingerStyle, Note, Song, place, rock_guitar
from notes.rock import finger_vibrato

# One bar per line. Explicit strings keep the two performances on the same frets.
LINES = [
    "2/62/1 2/65/1 2/67/6",
    "2/65/2 2/62/1 2/60/1 2/62/4",
    "1/67/1 1/69/1 1/72/6",
    "1/69/2 1/67/1 1/65/1 1/64/3 -/0/1",
    "1/69/1 1/72/1 1/74/6",
    "1/77/4 1/76/1 1/74/1 1/72/2",
    "2/69/3 2/67/1 2/65/2 2/64/2",
    "2/62/8",
]


def build(style=None):
    events = []
    bpm = 84
    for bar, line in enumerate(LINES):
        tick = 0
        level = (.65, .56, .74, .6, .83, .78, .65, .54)[bar]
        for word in line.split():
            string, pitch, length = word.split("/")
            width = int(length)
            if string != "-":
                pos = 8*bar+tick
                wire = int(string)
                note = Note(int(pitch), width/2, level*(.84 if width == 1 else 1.)).param(string=wire)
                if width >= 4:
                    duration = width*30/bpm
                    pulses = (style.pulses(duration, seed=pos) if style else
                              finger_vibrato(duration, wire=wire, seed=pos, slow=True))
                    note = note.param(vibrato_pulses=pulses)
                events.append((pos/2, note))
            tick += width
        assert tick == 8
    guitar = rock_guitar("lead", style="ballad")
    return Song(guitar(place(events, length=32)), title="Slow Tide", key="D minor", bpm=bpm,
                sample_rate=44100, seed=877, loudness=-22.)


path = os.getenv("NOTES_VIBRATO_PROFILE")
song = build(FingerStyle(**json.loads(Path(path).read_text())["slow"]) if path else None)
