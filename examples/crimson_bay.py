"""Crimson Bay. An instrumental in D minor for two guitars, bass and drums.

NOTES_BAY selects band, lead, soft, old, bridge, pedal, tense, hot or clean.
All lead tracks share their notes, pick articulations, stops and tempo.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import (
    BassGuitar,
    Cabinet,
    Delay,
    Fader,
    Note,
    PedalDrive,
    RockKit,
    Room,
    SingleCoilGuitar,
    Song,
    SteelGuitar,
    Track,
    TwoStageDrive,
    place,
)
from notes.engine.coil import OPEN
from notes.ir import GM_DRUMS

CHART = [
    "d",
    "b",
    "f",
    "c",
    "d",
    "b",
    "g",
    "a",
    "d",
    "b",
    "f",
    "c",
    "g",
    "b",
    "a",
    "a",
    "f",
    "c",
    "d",
    "b",
    "g",
    "d",
    "b",
    "a",
    "d",
    "b",
    "f",
    "c",
    "g",
    "a",
    "d",
    "d",
]
LENGTH = len(CHART) * 3
# Bass and compact upper voicings on D, G and B strings.
VOICES = {
    "d": (38, 53, 57, 62),
    "b": (34, 53, 58, 62),
    "f": (29, 53, 57, 60),
    "c": (36, 52, 55, 60),
    "g": (31, 50, 58, 62),
    "a": (33, 52, 57, 61),
}

# Durations in sixteenths. The first sigh falls from A to F then touches E.
# The same shape returns from a bent note before the last verse.
MELODY = [
    "69s:5 65:1 64:2 62:4",
    "-:2 58:2 62h:2 65:4 64:2",
    "60:3 62h:1 65:2 69:5 67:1",
    "64:6 -:3 60:1 62h:2",
    "69s:5 65:1 64:2 62:2 57:2",
    "58:4 60:2 62:3 65:1 69:2",
    "67:3 65:1 62:2 58:4 55:2",
    "57:5 61s:3 -:4",
    "69:4 72h:2 69:2 65:2 62:2",
    "65:3 62:1 58:2 62h:4 -:2",
    "60:2 65:2 69:2 72s:4 69:2",
    "67:5 64:1 60:2 55:4",
    "58:3 62:1 67:2 70:4 69:2",
    "65:4 62:2 58:3 60:1 62:2",
    "61:3 64h:1 69:2 73s:5 69:1",
    "64:4 61:2 57:3 -:3",
    "-:2 65:1 67h:1 69:2 72:6",
    "74b:6 72:2 67:2 64:2",
    "65s:3 69:1 72:2 74:3 76h:1 77:2",
    "77:6 74:2 70:4",
    "67:1 69h:1 70:2 74:2 77s:5 74:1",
    "72:2 69:2 65:2 62:6",
    "58:2 62h:2 65:2 70:3 69:1 65:2",
    "67b:7 64:2 -:3",
    "69s:5 65:1 64:2 62:4",
    "58:3 62h:1 65:2 70:4 69:2",
    "72:4 69:2 65:2 64:2 60:2",
    "67:6 64:4 -:2",
    "58:2 62h:2 67:2 70:3 69:1 67:2",
    "64:3 61:1 57:2 61s:4 64:2",
    "65:5 64:1 62:6",
    "50:10 -:2",
]
TEMPO = [
    (0, 91),
    (6, 94),
    (12, 96),
    (20, 92),
    (23, 84),
    (24, 99),
    (36, 101),
    (42, 95),
    (46, 86),
    (48, 101),
    (55, 105),
    (60, 108),
    (69, 103),
    (71, 91),
    (72, 97),
    (81, 94),
    (87, 91),
    (90, 81),
    (92, 74),
    (93, 63),
]


def at(bar, t):
    return 3 * bar + Fraction(str(round(t, 6))) / 4


def theme():
    out = []
    prev = None
    for i, bar in enumerate(MELODY):
        t = 0
        for word in bar.split():
            code, length = word.split(":")
            w = int(length)
            if code != "-":
                pitch = int(code.rstrip("shb"))
                wire = next(j for j, p in enumerate((72, 66, 61, 55, 49, 40), 1) if pitch >= p)
                if code.endswith("h"):
                    wire = prev
                if i == 31:
                    wire = 5
                assert 0 <= pitch - OPEN[wire - 1] <= 17
                touch = 0.805 if t in (0, 6) else 0.749 if w >= 4 else 0.582 if w == 1 else 0.672
                power = (
                    0.84
                    if i < 4
                    else 0.94
                    if i < 8
                    else 0.99
                    if i < 16
                    else 1.08
                    if i < 24
                    else 0.97
                    if i < 30
                    else 0.8
                )
                params = dict(string=wire, pick_hardness=0.5 if i < 16 else 0.545)
                if code.endswith("h"):
                    params.update(legato=True, source_gain_db=2.2)
                if code.endswith("s"):
                    params.update(slide=-2.0, slide_time=0.115 if i < 8 else 0.078)
                if code.endswith("b"):
                    params.update(
                        bend=2.0, bend_start=0.075, bend_time=0.27, vibrato=0.114, vibrato_rate=5.0, vibrato_delay=0.41
                    )
                elif w >= 4:
                    params.update(vibrato=0.068 if i < 16 else 0.099, vibrato_rate=4.88, vibrato_delay=0.207)
                if i == 31:
                    params.update(damp_strings=(1, 2, 3, 4, 6))
                gate = w / 4 - (0.03 if w == 1 or code.endswith("h") else 0.055)
                if w >= 5:
                    gate += 0.03
                out.append(
                    (at(i, t + 0.023), Note(pitch, Fraction(str(round(gate, 5))), power * touch).param(**params))
                )
                prev = wire
            t += w
        assert t == 12, (i, t)
    return place(out, length=LENGTH)


def comp():
    bass, acoustic, kit = [], [], []

    def drum(i, t, key, v, **params):
        item = Note(GM_DRUMS[key], 0.13, v).param(sound=key, **params)
        kit.append((at(i, t), item))

    for i, label in enumerate(CHART):
        root, *voicing = VOICES[label]
        loud = 8 <= i < 24
        if i not in (0, 1, 7, 15, 23, 31):
            grid = [(0, 0), (2, 1), (4, 2), (8, 1), (10, 2)] if i < 8 or i >= 24 else [(0, 0), (4, 2), (6, 1), (6.1, 2)]
            if 16 <= i < 22:
                grid = [(0, 0), (6, 1), (6.11, 2)]
            for t, idx in grid:
                gate = 0.46 if t == 4 and loud else (0.64 if t < 6 else 0.43)
                n = Note(voicing[idx], gate, 0.59 if idx == 0 else 0.52)
                acoustic.append((at(i, t + 0.067), n.param(string=4 - idx, pick_hardness=0.37)))
        if i in (0, 1):
            continue
        if i == 31:
            bass.append((at(i, 0), Note(38, 2.38, 0.67)))
            drum(i, 0, "kick", 0.69)
            drum(i, 0, "crash", 0.42)
            continue
        strength = 0.78 if loud else 0.69
        if i in (7, 15, 23):
            shape = [(0, root, 1.31, 0.84), (6, root, 0.67, 0.78)]
        elif i in (3, 6, 11, 13, 17, 19, 21, 26, 28):
            shape = [
                (0, root, 1.41, 1.0),
                (6, root + 7, 0.6, 0.87),
                (9, root, 0.31, 0.73),
                (11, VOICES[CHART[i + 1]][0] + 1, 0.21, 0.77),
            ]
        elif i in (24, 25, 30):
            shape = [(0, root, 2.63, 1.0)]
        else:
            shape = [(0, root, 1.31, 1.0), (6, root + 7, 0.7, 0.84), (10, root, 0.36, 0.78)]
        for t, p, w, v in shape:
            bass.append((at(i, t), Note(p, w, v * strength)))
        if i in (2, 3, 24, 25):
            if i in (3, 25):
                for j, k in enumerate(("tom_hi", "tom_mid", "tom_floor")):
                    drum(i, 6 + j * 2, k, 0.43 + 0.095 * j)
            continue
        drum(i, 0, "kick", 0.825 if loud else 0.69)
        if i in (4, 8, 16, 20, 26):
            drum(i, 0, "crash", 0.54 if loud else 0.43)
        if i in (7, 15, 23, 29):
            drum(i, 6.035, "snare", 0.7)
            if i == 23:
                continue
            for j, k in enumerate(("snare", "tom_hi", "tom_mid", "tom_floor")):
                drum(i, 8 + j, k, 0.45 + j * 0.091)
            continue
        drum(i, 6.042, "snare" if loud or i >= 26 else "rim", 0.73 if loud else 0.55)
        if i % 2:
            drum(i, 4, "kick", 0.62)
        if i in (9, 12, 16, 17, 18, 20, 22, 27, 28):
            drum(i, 9, "kick", 0.71)
        for t in (0, 2, 4, 6, 8, 10):
            if t == 0 and i in (4, 8, 16, 20, 26):
                continue
            if 16 <= i < 23:
                drum(i, t, "ride", 0.416 if t % 6 == 0 else 0.297, ride_position=0.73)
            else:
                drum(i, t, "hat", 0.402 if t % 6 == 0 else 0.27, hat_openness=0.41 if t == 10 else 0.137)
    drum_model = RockKit(
        shell_model="studio",
        shell_overheads=0.61,
        shell_ambience=0.22,
        resonant_snare=True,
        wire_brightness=0.32,
        hat_model="plates",
        hat_color=0.26,
        cymbal_model="bronze",
    )
    steel = SteelGuitar(attack="prepared", pick_hardness=0.38, sympathetic=0.31)
    low = Track("bass", BassGuitar.articulated(tone=0.43), gain=-5.4)(place(bass, length=LENGTH))
    pulse = Track("kit", drum_model, gain=-1.85)(place(kit, length=LENGTH))
    low = low | Track("steel", steel, pan=-0.3, gain=-4.25, fx=(Room(decay=0.71, mix=0.114),))(
        place(acoustic, length=LENGTH)
    )
    return low | pulse


def build(take):
    assert len(MELODY) == len(CHART)
    if take not in ("band", "lead", "soft", "old", "bridge", "pedal", "tense", "hot", "clean"):
        raise ValueError("unknown NOTES_BAY take")
    improved = take not in ("old", "pedal")
    model = SingleCoilGuitar.round_pick(
        amplified=False,
        sympathetic_model="extended" if improved else "standard",
        sympathetic=2.0 if improved else 1.0,
        pick_return=0.36,
    )
    pedal = TwoStageDrive.rodent(input_db=-31.0)
    if take in ("old", "bridge"):
        pedal = PedalDrive.rodent(input_db=-31.0)
    if take in ("soft", "tense"):
        pedal = TwoStageDrive.drop_kick(take, input_db=-33.0)
    if take == "hot":
        pedal = TwoStageDrive.rodent(input_db=-21.0)
    fx = () if take == "clean" else (pedal,)
    fx += (Cabinet(model="combo", room=0.0),)
    if take == "band":
        ride = Fader(
            points=[
                (0, -1.7),
                (6, -0.6),
                (12, 0.2),
                (20, 0.65),
                (23, -1.3),
                (24, 0.64),
                (36, 0.89),
                (44, 0.1),
                (47, -1.5),
                (48, 0.8),
                (58, 1.37),
                (63, 1.96),
                (70, 1.24),
                (72, -2.36),
                (78, -0.5),
                (83, 0.68),
                (89, 0.54),
                (93, -1.2),
                (96, -5.0),
            ]
        )
        fx += (
            ride,
            Delay(time=0.75, mix=0.082, feedback=0.235, tone=2200.0),
            Room(size=0.63, decay=1.38, damp=0.56, mix=0.153),
        )
    high = Track("lead", model, fx=fx, pan=0.105 if take == "band" else 0.0, gain=1.65 if take == "band" else 0.0)(
        theme()
    )
    return Song(
        high | comp() if take == "band" else high,
        bpm=91,
        meter="6/8",
        key="D minor",
        seed=337,
        sample_rate=44100,
        tempo=TEMPO,
        title="Crimson Bay",
        loudness=-21.8,
    )


song = build(os.environ.get("NOTES_BAY", "band"))
