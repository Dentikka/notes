"""Ash Current. Electric guitar into a driven stack, with selectable pickup."""

import json
import os
from fractions import Fraction as Q
from pathlib import Path

from notes import Cabinet, Filter, Note, Room, SingleCoilGuitar, Song, Track, TwoStageDrive, place

# Sixteen sixteenths per bar. A group shares one string and one pick stroke.
LINES = [
    "5:45/3 4:52/1 3:57/4,60/2,57/2 4:55/3 -:0/1",
    "4:53/4,52/2 5:48/2 5:45/6 -:0/2",
    "3:57/2,60/2 2:64/4 2:67b/5 -:0/3",
    "2:65/3,64/1,62/2 3:60/3,59/1,57/5 -:0/1",
    "4:50/2,53/2 3:57/3,60/1 2:62/5 2:65/3",
    "1:69/5,67/1,65/2 2:64/3,62/1 3:60/4",
    "2:64/2 2:67/2,69/4 1:72/4,74/2,76/2",
    "1:79b/6 1:76/2 1:74/3,72/2 -:0/3",
    "1:69/3 2:64/1 2:69/4,72/2,69/2 2:67/3 -:0/1",
    "2:65/4,64/2 3:60/2 3:57/5 -:0/3",
    "4:50/2,52/1,53/2 3:57/3 3:59/2,60/2,59/2,56/2",
    "3:57/6 4:52/2 5:45/7 -:0/1",
]


def build(mic, filter_position=.5, envelopes=(), bridge_attack=0., profile="standard", treble=(), *,
          input_db=-35., tracking=False, pickup="bridge"):
    if pickup not in ("bridge", "neck", "couple"):
        raise ValueError("expected bridge, neck or couple")
    events = []
    for i, bar in enumerate(LINES):
        tick = 0
        for group in bar.split():
            string, notes = group.split(":")
            for j, word in enumerate(notes.split(",")):
                token, n = word.split("/")
                n = int(n)
                if string != "-":
                    k = int(token.rstrip("b"))
                    w = int(string)
                    assert 0 <= k - (64, 59, 55, 50, 45, 40)[w - 1] <= 20
                    controls = dict(string=w, legato=bool(j))
                    if token.endswith("b"):
                        controls.update(bend=2.0, bend_start=0.106, bend_time=0.29)
                    if n >= 4:
                        controls.update(vibrato=0.107, vibrato_rate=5.1, vibrato_delay=0.33)
                    v = (0.79 if not j else 0.67) * (0.89 if i < 2 or i > 8 else 1.0)
                    events.append((4 * i + Q(tick, 4), Note(k, Q(n, 4), v).param(**controls)))
                tick += n
        assert tick == 16
    g = SingleCoilGuitar.dual_pick(
        bridge_only=pickup == "bridge",
        neck_only=pickup == "neck",
        bridge_profile=profile,
        bridge_attack=bridge_attack,
        pick_envelopes=envelopes,
        pick_treble=treble,
        amplified=False,
        linked_stops=True,
        fret_response=1.0,
        pick_softness=1.0,
        pick_focus=1.0,
        length_loss=1.0,
        wire_dispersion=1.0,
        wound_loss=1.0,
        pick_return=0.31,
    )
    clipping = dict(second_bias=-.6, bias_tracking=-1.5) if tracking else {}
    fx = (
        TwoStageDrive.rodent(input_db=input_db, filter_position=filter_position, **clipping),
        Cabinet(model=mic, room=0.0, tone=0.16),
        Filter(cutoff=3850.0),
        Filter(kind="peak", cutoff=2300.0, gain_db=-7.5, q=0.92),
        Room(decay=0.72, mix=0.066),
    )
    return Song(
        Track("lead", g, fx=fx)(place(events, length=48)),
        title="Ash Current",
        key="A minor",
        bpm=99,
        sample_rate=44100,
        seed=511,
        loudness=-21.5,
        tempo=[(0, 96), (8, 100), (16, 103), (24, 108), (30, 99), (32, 97), (40, 93), (44, 76)],
    )


path = os.getenv("NOTES_PICK_ENVELOPES")
treble_path = os.getenv("NOTES_PICK_TREBLE")
song = build(os.getenv("NOTES_MIC", "stack_ribbon"), float(os.getenv("NOTES_RODENT_FILTER", ".5")),
             json.loads(Path(path).read_text(encoding="utf-8")) if path else (),
             float(os.getenv("NOTES_BRIDGE_ATTACK", "0")), os.getenv("NOTES_BRIDGE_PROFILE", "standard"),
             json.loads(Path(treble_path).read_text(encoding="utf-8")) if treble_path else (),
             input_db=float(os.getenv("NOTES_RODENT_INPUT", "-35")), tracking=os.getenv("NOTES_RODENT_TRACK") == "1",
             pickup=os.getenv("NOTES_SHIFT_PICKUP", "bridge"))
