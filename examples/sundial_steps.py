"""Sundial Steps. A clean electric guitar waltz with answering upstrokes."""
import json
import os
from fractions import Fraction as Q
from pathlib import Path

from notes import Cabinet, Note, Room, SingleCoilGuitar, Song, Track, place, strum
from notes.ears.string_onsets import StringOnsets
from notes.ears.strum import StrumClock

# Each four-bar phrase turns around the same rising upper voice.
BARS = [
    ("xx0211", "down", .69, 67, 69),
    ("xx3333", "up", .55, 69, 65),
    ("xx2333", "down", .63, 64, 67),
    ("xx2223", "up", .56, 64, None),
    ("xx0211", "down", .68, 67, 69),
    ("xx3565", "up", .65, 72, 69),
    ("xx5433", "down", .75, 69, 70),
    ("xx5555", "up", .58, 67, None),
    ("xx3333", "down", .69, 69, 65),
    ("xx2323", "up", .52, 65, 64),
    ("xx0211", "down", .48, 64, 62),
    ("xx0231", "up", .45, None, None),
]


def build(profiles):
    tempo = [(0, 78), (9, 73), (12, 86), (24, 80), (30, 70), (33, 59)]
    events = []
    for i, (shape, way, power, first, last) in enumerate(BARS):
        bpm = next(speed for beat, speed in reversed(tempo) if beat <= i*3)
        frets = tuple(None if c == "x" else int(c) for c in shape)
        options = dict(direction=way)
        if "gestures" in profiles:
            row = profiles["gestures"][i]
            take = StringOnsets(**row)
            if take.direction != way or sorted(w for w, _ in take.contacts_ms) != [1, 2, 3, 4]:
                raise ValueError("gesture does not match the written chord")
            options = take.options(bpm)
        elif profiles:
            options = StrumClock(**profiles[way]).options(frets, bpm)
        if profiles:
            options["accent_db"] = 4. if way == "down" else -12.
        chord = strum(frets, Q(7, 4) if first else 3, vel=power, stroke="brush", **options)
        events.append((i*3, chord))
        for j, key in enumerate((first, last)):
            if key is not None:
                wire = 1 if key >= 64 else 2
                n = Note(key, .44 if last else .84, power*(1.04 if j == 0 else .88))
                events.append((i*3+2+Q(j, 2), n.param(string=wire)))
    lead = SingleCoilGuitar.flatwound(amplified=False, flatwound_bloom=float(os.getenv("NOTES_BLOOM", "0")))
    track = Track("electric", lead, fx=(Cabinet(model="combo", room=0.), Room(decay=1.05, mix=.09)))
    return Song(track(place(events, length=36)), title="Sundial Steps", key="D minor", bpm=78,
                meter="3/4", tempo=tempo, sample_rate=44100, seed=916, loudness=-22.)


path = os.getenv("NOTES_STRUM_CLOCK")
song = build(json.loads(Path(path).read_text(encoding="utf-8")) if path else {})
