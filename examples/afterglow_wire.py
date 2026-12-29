"""Afterglow Wire. A low answer returns two octaves higher."""
import json
import os
from fractions import Fraction as Q
from pathlib import Path

from notes import Cabinet, Filter, Note, Room, SingleCoilGuitar, Song, Track, TwoStageDrive, place

# String, fret and length in eighth notes. Each bar starts with a new stroke.
BARS = [
    (.68, "4/2/6"),
    (.56, "5/10/3 4/7/1 3/7/2"),
    (.75, "3/10/2 3/7/3 4/7/1"),
    (.57, "5/7/5"),
    (.64, "3/2/2 3/7/2 2/3/2"),
    (.78, "2/10/5 2/6/1"),
    (.72, "1/3/3 1/1/1 2/3/2"),
    (.61, "3/7/5"),
    (.81, "2/17/6"),
    (.75, "1/15/3 1/17/1 1/10/2"),
    (.65, "1/13/2 1/10/3 2/10/1"),
    (.52, "4/2/6"),
    (.43, "5/5/6"),
]


def build(losses=(), *, pickup="neck", balance=()):
    if pickup not in ("neck", "bridge"):
        raise ValueError("expected neck or bridge")
    guitar = SingleCoilGuitar.dual_pick(
        neck_only=pickup == "neck", bridge_only=pickup == "bridge", pickup_balance=balance,
        amplified=False, pick_softness=1., pick_focus=1., length_loss=1.,
        wire_dispersion=1., wound_loss=1., b_string_loss=1., pick_return=.31, fret_losses=losses,
    )
    effects = (TwoStageDrive.rodent(input_db=-15., filter_position=.84, bias_tracking=-1.5, second_bias=-.6),
               Cabinet(model="stack_ribbon", tone=.16, room=0.), Filter(cutoff=3850.),
               Filter(kind="peak", cutoff=2300., gain_db=-7.5, q=.92), Room(decay=1.28, mix=.095))
    events = []
    for i, (power, bar) in enumerate(BARS):
        tick = 0
        for word in bar.split():
            string, fret, n = map(int, word.split("/"))
            key = (64, 59, 55, 50, 45, 40)[string-1] + fret
            note = Note(key, Q(n, 2)-Q(1, 16), power*(.8 if n == 1 else 1.)).param(string=string)
            if n >= 3 and i not in (0, 11):
                note = note.param(vibrato=.115, vibrato_rate=5.1, vibrato_delay=.48)
            events.append((i*3+Q(tick, 2), note))
            tick += n
    return Song(Track("lead", guitar, fx=effects)(place(events, length=3*len(BARS))), title="Afterglow Wire",
                key="D minor", meter="3/4", bpm=67, tempo=[(0, 67), (12, 72), (24, 69), (33, 54)],
                sample_rate=44100, seed=721, loudness=-22.)


path = os.getenv("NOTES_ELECTRIC_LOSSES")
profile = os.getenv("NOTES_PICKUP_BALANCE")
song = build(json.loads(Path(path).read_text(encoding="utf-8")) if path else (),
             pickup=os.getenv("NOTES_WIRE_PICKUP", "neck"),
             balance=json.loads(Path(profile).read_text(encoding="utf-8")) if profile else ())
