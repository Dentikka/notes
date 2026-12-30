"""Deep Tide. Eight bars for unaccompanied bass in D minor."""
import json
import os
from fractions import Fraction
from pathlib import Path

from notes import BassGuitar, Note, Song, Track, place

# Eighth-note position, string, fret, length, velocity, attack.
BARS = [
    [(0, 3, 5, 5, .76, "finger"), (5, 2, 3, 1, .52, "finger"), (6, 2, 5, 2, .66, "finger")],
    [(0, 2, 7, 6, .79, "finger"), (6, 1, 5, 1, .57, "pop"), (7, 2, 7, 1, .60, "finger")],
    [(0, 4, 6, 5, .78, "thumb"), (6, 2, 3, 2, .65, "pop")],
    [(0, 3, 3, 3, .71, "finger"), (3, 3, 7, 2, .54, "finger"), (5, 2, 5, 3, .73, "finger")],
    [(0, 3, 5, 5, .83, "pick"), (5, 2, 3, 1, .58, "pick"), (6, 2, 7, 2, .69, "pick")],
    [(0, 1, 5, 5, .74, "pop"), (5, 1, 3, 1, .57, "finger"), (6, 1, 2, 2, .62, "finger")],
    [(0, 4, 5, 4, .72, "finger"), (4, 3, 7, 2, .58, "finger"), (6, 3, 4, 2, .54, "finger")],
    [(0, 3, 5, 8, .70, "finger")],
]


def build(stiffness=(), losses=(), voicing=(), strings=()):
    bass = BassGuitar.studio(strike_model="travel", open_stiffness=stiffness, fret_losses=losses,
                             bass_profile=voicing, string_voicing=strings)
    events = []
    for i, bar in enumerate(BARS):
        for t, wire, fret, length, velocity, mode in bar:
            key = (43, 38, 33, 28)[wire-1] + fret
            note = Note(key, Fraction(length, 2)-Fraction(1, 24), velocity).param(string=wire, technique=mode)
            events.append((4*i+Fraction(t, 2), note))
    return Song(Track("bass", bass)(place(events, length=32)), title="Deep Tide", key="D minor",
                bpm=88, tempo=[(0, 88), (16, 92), (27, 84), (28, 76)], sample_rate=44100, seed=441, loudness=-23.)


profile = os.getenv("NOTES_BASS_PROFILE")
loss_path = os.getenv("NOTES_BASS_LOSSES")
tone_path = os.getenv("NOTES_BASS_VOICING")
wire_path = os.getenv("NOTES_BASS_STRINGS")
song = build(json.loads(Path(profile).read_text(encoding="utf-8"))["open_stiffness"] if profile else (),
             json.loads(Path(loss_path).read_text(encoding="utf-8")) if loss_path else (),
             json.loads(Path(tone_path).read_text(encoding="utf-8")) if tone_path else (),
             json.loads(Path(wire_path).read_text(encoding="utf-8")) if wire_path else ())
