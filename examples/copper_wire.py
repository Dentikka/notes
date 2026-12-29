"""Copper Wire. B minor lead with hammer-ons, pull-offs and an octave answer."""

import os
from fractions import Fraction as Q

from notes import (
    BassGuitar,
    Cabinet,
    Filter,
    Note,
    RockKit,
    Room,
    SingleCoilGuitar,
    Song,
    Track,
    TwoStageDrive,
    hit,
    place,
)

# Each group starts with a pick on the indicated string.
BARS = [
    (35, "3:59/2,62/2,59/3 4:57/1,59/4 3:62/2,64/2"),
    (31, "2:66/4,64/2,62/2 3:59/3,57/1 4:55/4"),
    (35, "3:59/2,62/2,59/3 4:57/1,59/4 3:62/2,64/2"),
    (31, "2:66/3,64/1,62/4 3:59/2,57/2 4:55/3 -:0/1"),
    (38, "2:62/2,64/1,66/3 1:69/2,71/3,69/1 2:66/4"),
    (33, "1:69/3,71/1,73/4 1:76/3,74/2,73/1,71/2"),
    (31, "1:71/2,74/2,71/3 2:69/1,71/4 1:74/2,76/2"),
    (30, "1:78/5,76/1,74/2 1:73/3,71/1,70/4"),
    (35, "1:71/7,69/1 2:66/3,64/1,62/4"),
    (35, "3:59/14 -:0/2"),
]
END = 4 * len(BARS)


def build(amount, *, neck_only=False, warm=False, excitation=0.):
    lead, bass, kit = [], [], []
    for i, (root, bar) in enumerate(BARS):
        tick = 0
        for group in bar.split():
            wire, notes = group.split(":")
            for j, item in enumerate(notes.split(",")):
                k, n = map(int, item.split("/"))
                if wire != "-":
                    opts = dict(string=int(wire), legato=bool(j))
                    if n >= 4:
                        opts.update(vibrato=0.107, vibrato_rate=5.1, vibrato_delay=0.22)
                    vel = (0.8 if not j else 0.72) * (0.9 if i < 2 else 1.0)
                    lead.append((4 * i + Q(tick, 4), Note(k, Q(n, 4), vel).param(**opts)))
                tick += n
        assert tick == 16
        if i < 2:
            continue

        def drum(t, s, v, bar=i):
            kit.append((4 * bar + Q(t, 4), hit(s, 0.12, v)))

        drum(0, "kick", 0.88)
        if i in (2, 6, 9):
            drum(0, "crash", 0.53)
        if i == 9:
            bass.append((4 * i, Note(root, 3.35, 0.76)))
            continue
        for t, k, n, v in [(0, root, 5, 0.82), (6, root, 3, 0.68), (10, root + 7, 2, 0.61), (12, root, 3, 0.73)]:
            bass.append((4 * i + Q(t, 4), Note(k, Q(n, 4), v)))
        drum(4, "snare", 0.82)
        drum(6, "kick", 0.69)
        drum(10, "kick", 0.78)
        drum(12, "snare", 0.87)
        for t in range(0, 14 if i in (5, 8) else 16, 2):
            drum(t, "ride" if i >= 6 else "hat", 0.46 if t % 4 == 0 else 0.30)
        if i in (5, 8):
            drum(14, "tom_mid", 0.66)
            drum(15, "tom_floor", 0.81)
    guitar = SingleCoilGuitar.dual_pick(
        amplified=False,
        linked_stops=True,
        neck_only=neck_only,
        bridge_only=warm,
        bridge_profile="warm" if warm else "standard",
        bridge_attack=float(warm),
        fret_excitation=excitation,
        fret_response=amount,
        pick_softness=1.0,
        pick_focus=1.0,
        length_loss=1.0,
        wire_dispersion=1.0,
        wound_loss=1.0,
        pick_return=0.31,
    )
    fx = (
        TwoStageDrive.rodent(input_db=-35.0),
        Cabinet(model="stack_mic", tone=0.16, room=0.0),
        Filter(cutoff=3850.0),
        Filter(kind="peak", cutoff=2300.0, gain_db=-7.5, q=0.92),
        Room(decay=0.88, mix=0.065),
    )
    part = Track("lead", guitar, gain=3.8, fx=fx)(place(lead, length=END))
    part |= Track("bass", BassGuitar.studio(strike_model="travel"), gain=-3.2)(place(bass, length=END))
    part |= Track("kit", RockKit.acoustic(shell_overheads=0.5, shell_ambience=0.15), gain=-1.2)(place(kit, length=END))
    return Song(
        part,
        title="Copper Wire",
        bpm=100,
        key="B minor",
        sample_rate=44100,
        seed=771,
        tempo=[(0, 100), (8, 104), (16, 108), (28, 104), (32, 97), (36, 82)],
        loudness=-22.0,
    )


song = build(
    {"before": 0.0, "hammer": (1.0, 0.0), "after": 1.0}[os.getenv("NOTES_COPPER", "after")],
    neck_only={"both": False, "neck": True, "warm": False}[os.getenv("NOTES_COPPER_PICKUP", "both")],
    warm=os.getenv("NOTES_COPPER_PICKUP") == "warm",
    excitation=float(os.getenv("NOTES_COPPER_EXCITATION", "0")),
)
