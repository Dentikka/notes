"""Signal Yard. A clean electric étude with a low pedal and a rising sixth."""

import os
from fractions import Fraction as Q

from notes import Cabinet, Filter, Note, Room, SingleCoilGuitar, Song, Track, TwoStageDrive, place

# Bass string, root, upper line in sixteenth-note steps.
BARS = [
    (6, 42, "3:57/3,59/1 2:61/4 1:69/3,68/1"),
    (5, 50, "2:66/4 2:64/2,62/2 3:57/3 -:0/1"),
    (5, 45, "3:57/2 2:61/2 1:64/3,66/1 1:69/4"),
    (6, 40, "2:68/4 2:64/3 3:59/3 -:0/2"),
    (6, 42, "3:57/3,59/1 2:61/4 1:69/2,71/2"),
    (5, 50, "1:73/3,71/1,69/2 2:66/2 2:62/3 -:0/1"),
    (5, 47, "2:62/2,64/1,66/3 1:69/2 1:71/4"),
    (5, 49, "1:68/5,66/1,65/3 2:61/2 -:0/1"),
    (6, 42, "2:66/3,68/1 1:69/4 1:73/2,76/2"),
    (5, 50, "1:74/3,73/1,71/2 1:69/3 2:66/3"),
    (5, 49, "2:61/4 1:65/3,68/1 1:71/2 -:0/2"),
    (6, 42, "1:69/4,66/7 -:0/1"),
]


def build(profile, drive):
    events = []
    for i, (wire, root, line) in enumerate(BARS):
        weight = (0.68, 0.59, 0.63, 0.54, 0.67, 0.68, 0.72, 0.69, 0.79, 0.70, 0.61, 0.55)[i]
        events.append((i * 3, Note(root, 2.77, weight * 0.76).param(string=wire)))
        if i in (0, 2, 4, 6, 8, 11):
            events.append((i * 3 + Q(3, 4), Note(root + 7, 1.35, weight * 0.48).param(string=wire - 1)))
        tick = 0
        for group in line.split():
            string, text = group.split(":")
            for j, word in enumerate(text.split(",")):
                key, n = map(int, word.split("/"))
                if string != "-":
                    params = dict(string=int(string), legato=bool(j))
                    if n >= 4:
                        params.update(vibrato=0.076, vibrato_rate=5.0, vibrato_delay=0.29)
                    events.append(
                        (
                            3 * i + Q(tick, 4) + Q(1, 48),
                            Note(key, Q(n, 4), weight * (0.90 if j else 1.0)).param(**params),
                        )
                    )
                tick += n
        assert tick == 12
    source = SingleCoilGuitar.dual_pick(
        neck_only=True,
        neck_profile=profile,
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
    fx = (
        (
            TwoStageDrive.rodent(input_db=-35.0),
            Cabinet(model="stack_mic", tone=0.16, room=0.0),
            Filter(cutoff=3850.0),
            Filter(kind="peak", cutoff=2300.0, gain_db=-7.5, q=0.92),
        )
        if drive
        else ()
    )
    track = Track("electric", source, fx=(*fx, Room(decay=0.86, mix=0.071)))
    return Song(
        track(place(events, length=36.1)),
        title="Signal Yard",
        key="F# minor",
        meter="6/8",
        seed=163,
        bpm=84,
        sample_rate=44100,
        loudness=-23.0,
        tempo=[(0, 82), (6, 84), (12, 87), (18, 89), (21, 82), (24, 90), (30, 80), (33, 68)],
    )


song = build(os.getenv("NOTES_SITE", "single"), os.getenv("NOTES_DRIVE", "0") == "1")
