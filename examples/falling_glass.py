"""Falling Glass. An electric guitar climbs and answers in the low register."""
import os
from fractions import Fraction as Q

from notes import Cabinet, Filter, Note, Room, SingleCoilGuitar, Song, Track, TwoStageDrive, place

# One pick per group. Pitch/duration in sixteenths/optional left-hand level in dB.
BARS = [
    "1:79/3,76/3/-8 2:74/2,71/3/-5 3:67/4",
    "2:71/2,69/2/-4 3:67/2,64/4/-3 4:62/2,59/3/-2",
    "4:60/3,59/1/-4,57/3/-6 5:55/3,52/5/-2",
    "6:43/2,40/4/0 5:47/2 4:52/6",
    "3:64/1,67/2 2:71/2,74/2 1:76/3,79/5",
    "1:81/4,79/2/-9,76/2/-3 2:74/2,71/5/-7",
    "2:72/3,71/1/-4,69/3/-6 3:67/3,64/4/-2",
    "4:62/2,59/3/-3 5:57/2,55/2/-4 4:54/5",
    "1:79/3,76/3/-6 2:74/2,71/3/-4 3:67/4",
    "3:66/2,64/4/-3 4:59/2 5:52/7",
]


def build(style):
    events = []
    for i, bar in enumerate(BARS):
        tick = 0
        for group in bar.split():
            string, notes = group.split(":")
            for j, spec in enumerate(notes.split(",")):
                pitch, length, *db = map(int, spec.split("/"))
                params = dict(string=int(string), legato=bool(j))
                if db and style == "scored":
                    params["fret_level_db"] = db[0]
                if length >= 4:
                    params.update(vibrato=.105, vibrato_rate=5.1, vibrato_delay=.24)
                vel = (.8 if not j else .74)*(.9 if i in (2, 3, 9) else 1.)
                events.append((4*i+Q(tick, 4), Note(pitch, Q(length, 4), vel).param(**params)))
                tick += length
        assert tick <= 16
    guitar = SingleCoilGuitar.dual_pick(
        amplified=False, bridge_only=True, bridge_profile="warm", bridge_attack=1., linked_stops=True,
        fret_response=1., fret_excitation=1., pick_softness=1., pick_focus=1., length_loss=1.,
        wire_dispersion=1., wound_loss=1., pull_off_level=float(style != "before"),
    )
    fx = (TwoStageDrive.rodent(input_db=-35., filter_position=.64), Cabinet(model="stack_ribbon", tone=.16, room=0.),
          Filter(cutoff=3850.), Filter(kind="peak", cutoff=2300., gain_db=-6., q=.92), Room(decay=1.12, mix=.09))
    return Song(Track("lead", guitar, fx=fx)(place(events, length=40)), title="Falling Glass", key="E minor",
                bpm=83, tempo=[(0, 83), (8, 80), (16, 93), (24, 86), (32, 82), (36, 71)],
                sample_rate=44100, seed=942, loudness=-22.)


song = build(os.getenv("NOTES_FALLING", "scored"))
