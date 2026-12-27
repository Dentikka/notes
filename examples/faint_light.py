"""Faint Light. A conversation between electric guitar and grand piano."""

import json
import os
from fractions import Fraction
from pathlib import Path

from notes import Cabinet, Delay, Fader, Note, Piano, Room, SingleCoilGuitar, Song, Track, TwoStageDrive, place
from notes.engine.coil import OPEN

CHART = tuple("FPFPAEBDGCPAEBDBGCFPBCF")
# F minor / D flat major / A flat major / E flat / B flat minor /
# D flat over F / G half diminished / C dominant.
CHORDS = {
    "F": (41, 48, 53, 56, 60, 67),
    "P": (37, 44, 49, 53, 60, 65),
    "A": (32, 44, 51, 55, 60, 63),
    "E": (39, 46, 51, 55, 58, 65),
    "B": (34, 41, 46, 53, 56, 61),
    "D": (41, 49, 53, 56, 60, 65),
    "G": (31, 43, 49, 53, 58, 61),
    "C": (36, 43, 52, 55, 58, 64),
}
# Duration in sixteenths. The falling half step comes back in three registers.
# s - slide into a note, h - hammer-on/pull-off, b - bend one tone up.
GUITAR = [
    "-16",
    "-11 60:2 63:1 65h:2",
    "68s:5 67h:1 65:3 -2 60:2 63:1 65h:2",
    "68:4 67h:2 65:5 -5",
    "60:3 63h:1 67:2 68h:4 67:2 63:4",
    "58:5 55:3 -3 55:2 58h:1 60h:2",
    "61:4 65:2 68:3 70h:3 68:2 65:2",
    "60:6 61h:2 65:4 -4",
    "58:3 61h:1 65:4 67:2 65h:2 61:4",
    "60:8 64s:4 -4",
    "68s:6 72:2 73h:5 72:1 68:2",
    "70b:6 70:2 68:3 67h:1 63:4",
    "67:2 70h:2 75:5 73h:1 70:4 67:2",
    "65:8 -8",
    "-16",
    "-16",
    "-10 58:2 61h:2 65:2",
    "64:6 67:2 70h:4 67:2 64:2",
    "68s:5 67h:1 65:3 -2 60:2 63:1 65h:2",
    "68:3 72:1 73h:4 77:6 75h:2",
    "73:2 70:2 68:2 65:2 63:3 61h:1 58:4",
    "60:5 55:1 58h:2 60:2 64h:4 -2",
    "65s:13 -3",
]
TEMPO = [
    (0, 77),
    (4, 79),
    (8, 76),
    (12, 80),
    (24, 82),
    (35, 78),
    (38, 70),
    (40, 82),
    (48, 85),
    (55, 77),
    (56, 73),
    (60, 78),
    (64, 74),
    (68, 72),
    (72, 80),
    (76, 83),
    (84, 77),
    (87, 65),
    (88, 62),
]
LENGTH = 4 * len(CHART)
TAKES = ("duet", "previous", "lead", "old", "modes", "wide", "clean", "clean_old", "neck")


def solo():
    notes = []
    last = None
    for bar, phrase in enumerate(GUITAR):
        tick = 0
        for word in phrase.split():
            code, duration = word.split(":") if ":" in word else ("-", word[1:])
            count = int(duration)
            if code != "-":
                p = int(code.rstrip("shb"))
                string = next(i for i, lo in enumerate((71, 65, 60, 54, 49, 40), 1) if p >= lo)
                if code.endswith("h"):
                    string = last
                assert string is not None and 0 <= p - OPEN[string - 1] <= 17, (bar, p, string)
                linked = code.endswith("h")
                strength = 0.81 if tick == 0 else 0.60 if count == 1 else 0.755 if count >= 4 else 0.682
                dynamic = 0.87 if bar < 4 else 1.04 if bar in (10, 11, 12, 19) else 0.94
                gap = 0.024 if linked or count == 1 else 0.095 if count > 3 else 0.054
                cfg = dict(string=string, pick_hardness=0.49 if bar in (1, 2, 3, 13, 22) else 0.565)
                if linked:
                    cfg.update(legato=True, source_gain_db=1.35)
                if code.endswith("s"):
                    cfg.update(slide=-2.0, slide_time=0.092)
                if code.endswith("b"):
                    cfg.update(bend=2.0, bend_start=0.10, bend_time=0.235)
                if count >= 4:
                    cfg.update(
                        vibrato=0.097 if count >= 6 else 0.069,
                        vibrato_rate=5.13,
                        vibrato_delay=0.35 if count >= 6 else 0.215,
                    )
                note = Note(p, Fraction(str(round(count * 0.25 - gap, 4))), strength * dynamic).param(**cfg)
                late = 0 if tick == 0 else 8 if linked else 16
                notes.append((4 * bar + Fraction(tick * 250 + late, 1000), note))
                last = string
            tick += count
        assert tick == 16, (bar, tick)
    return place(notes, length=LENGTH)


def piano():
    notes = []
    pedal = []

    def add(bar, ms, key, gate, vel):
        notes.append((4 * bar + Fraction(ms, 1000), Note(key, Fraction(gate, 1000), vel)))

    for bar, s in enumerate(CHART):
        root, fifth, low, a, b, top = CHORDS[s]
        power = 0.9 if bar < 2 else 1.1 if 10 <= bar < 13 else 1.0 if 14 <= bar < 18 else 0.95
        # Clear the inner notes before the next harmony. The solo piano
        # phrases can ring a little longer than the accompaniment.
        depth = 0.57 if bar in (0, 1, 14, 15, 16, 22) else 0.44
        pedal.extend(((4 * bar + Fraction(1, 16), depth), (4 * bar + Fraction(27, 8), 0.0)))
        if bar == 22:
            for j, p in enumerate((29, 41, 48, 53, 56, 60)):
                add(bar, j * 42, p, 3210 - j * 30, 0.56 - 0.025 * j)
            continue
        add(bar, 0, root, 1560, 0.58 * power)
        add(bar, 520, fifth, 965, 0.4 * power)
        if bar in (0, 1, 14, 15, 16):
            add(bar, 995, low, 1090, 0.44 * power)
            add(bar, 1510, a, 910, 0.41 * power)
            add(bar, 2020, root + 12, 1120, 0.46 * power)
            add(bar, 2510, b, 840, 0.37 * power)
            continue
        for ms, p, v in ((1020, a, 0.415), (1043, b, 0.472), (1990, low, 0.43)):
            add(bar, ms, p, 854, v * power)
        if bar not in (2, 6, 9, 13, 17, 18, 21):
            add(bar, 2760, top, 810, 0.446 * power)
            add(bar, 3270, b, 487, 0.38 * power)
        if bar in (9, 17, 21):
            for j, p in enumerate((43, 52, 58)):
                add(bar, 2490 + j * 19, p, 610, 0.465 * power)
    # Piano previews the guitar figure, then finishes the missing line.
    for bar, melody in (
        (0, [(240, 68, 950), (1230, 67, 261), (1510, 65, 1370), (3025, 60, 501), (3510, 63, 400)]),
        (1, [(12, 65, 980), (1155, 68, 1110), (2470, 65, 680)]),
        (3, [(2850, 72, 393), (3265, 70, 260), (3525, 68, 390)]),
        (13, [(2220, 70, 419), (2740, 73, 609), (3490, 72, 410)]),
        (14, [(18, 68, 923), (1010, 67, 387), (1500, 65, 880), (2520, 68, 398), (3000, 72, 917)]),
        (15, [(14, 73, 695), (730, 72, 175), (993, 70, 880), (1990, 65, 837), (3020, 61, 742)]),
        (16, [(7, 63, 222), (254, 61, 925), (1250, 58, 480), (1990, 55, 901)]),
    ):
        for k, (ms, p, gate) in enumerate(melody):
            add(bar, ms, p, gate, 0.68 if k == 0 or gate > 850 else 0.57)
    return place(notes, length=LENGTH), pedal


def build(take, profile=None):
    if take not in TAKES or len(CHART) != len(GUITAR):
        raise ValueError("unknown take or inconsistent chart")
    duo = take in ("duet", "previous")
    old = take in ("previous", "old", "clean_old")
    config = dict(amplified=False, sympathetic_model="extended", sympathetic=2.0, pick_return=0.34)
    if old:
        voice = SingleCoilGuitar.round_pick(**config)
    else:
        voice = SingleCoilGuitar.flex_pick(wide=take == "wide", **config)
        if take == "modes":
            voice = SingleCoilGuitar.flex_pick(pick_lead=0.0, **config)
    if take == "neck":
        if not profile:
            raise ValueError("NOTES_LIGHT_PROFILE must point at a fitted pickup JSON")
        preset = json.loads(Path(profile).read_text(encoding="utf-8"))["profiles"]["Fender Strat Clean Neck SC"]
        voice = SingleCoilGuitar.flex_pick(wide=preset["wide"], layout=preset["layout"], **config)
    fx = () if take in ("clean", "clean_old") else (TwoStageDrive.rodent(input_db=-37.0),)
    fx += (Cabinet(model="combo", room=0.0),)
    if duo:
        ride = Fader(
            points=[
                (0, -1.7),
                (8, 1.65),
                (23, 0.54),
                (33, 1.08),
                (39, -0.9),
                (40, 0.71),
                (49, 1.89),
                (53, 0.5),
                (56, -1.4),
                (66, -0.3),
                (76, 1.15),
                (83, 0.41),
                (87, -1.1),
                (89, 1.24),
                (92, -3.9),
            ]
        )
        fx += (
            ride,
            Delay(time=0.75, mix=0.071, feedback=0.202, tone=2240.0),
            Room(size=0.57, decay=1.52, mix=0.17, damp=0.58),
        )
    music = Track("electric", voice, pan=0.087 if duo else 0.0, gain=1.4 if duo else 0.0, fx=fx)(solo())
    if duo:
        keys, pedal = piano()
        grand = Piano.grand(
            register_model="balanced", damper_model="graded", key_return=1.0, restrike=1.0, repetition_damping=1.0
        )
        music = music | Track(
            "grand",
            grand,
            pan=-0.11,
            gain=12.8,
            sustain_pedal=pedal,
            fx=(Room(size=0.6, decay=1.38, damp=0.57, mix=0.18),),
        )(keys)
    return Song(
        music, title="Faint Light", bpm=77, tempo=TEMPO, key="F minor", sample_rate=44100, seed=565, loudness=-21.8
    )


song = build(os.environ.get("NOTES_LIGHT", "duet"), os.environ.get("NOTES_LIGHT_PROFILE"))
