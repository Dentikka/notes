"""Blue Hour. A slow electric quartet with a melody in two registers.

NOTES_BLUE selects band, wide, round, middle, clean, turbo, solo or hot.
The seven isolated takes use the same cabinet and the same 18-bar guitar
performance. All voices are procedural. No audio files are read.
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
    Piano,
    RockKit,
    Room,
    SingleCoilGuitar,
    Song,
    Track,
    place,
)
from notes.engine.coil import OPEN
from notes.ir import GM_DRUMS

# Each bar is in sixteenths. The first call climbs from F# to B,
# then falls away to D. Return the call on a different string.
MELODY = [
    "54s:5 57:1 59h:4 57:2 54:2 50:2",
    "52:3 54h:1 55:5 54:2 50:3 .:2",
    "54:3 57:1 59:3 62:1 64b:6 62:2",
    "61:6 59:2 57:5 .:1 54:2",
    "52s:3 55:1 59:5 57:2 55:2 54:3",
    "55:2 57h:1 59:4 62:2 64:1 66:4 64:2",
    "61:3 59:1 58:4 54:2 58:2 61:4",
    "59:7 .:3 62:2 64:2 66:2",
    # A longer upper phrase over the relative major.
    "69s:5 71:1 74:4 71:1 69:1 66:4",
    "67:3 66:1 64:2 62:2 59:5 62:1 64:2",
    "66:2 69:2 71b:7 69:1 66:2 64:2",
    "61:3 64h:1 69:3 67:2 64:3 61:2 57:2",
    "55:4 59:2 62:2 64:4 66:2 67:2",
    "66:3 64:1 61:2 58:2 54:5 .:3",
    # Back to the opening, delayed by an eighth and an octave up.
    ".:2 66s:3 69:1 71h:4 69:2 66:2 62:2",
    "64:3 66h:1 67:4 66:2 62:2 59:2 55:2",
    "54:3 58:1 61:4 64:2 61:2 58:2 54:2",
    "59s:16",
]
CHART = ["b", "g", "d", "a", "e", "g", "f", "b", "d", "g", "b", "a", "e", "f", "b", "g", "f", "b"]
# bass guitar, then a sparse piano voicing above it
HARMONY = {
    "b": (35, 47, 54, 62, 69),
    "g": (31, 43, 50, 59, 66),
    "d": (38, 50, 57, 62, 66),
    "a": (33, 45, 52, 61, 64),
    "e": (28, 40, 52, 55, 62),
    "f": (30, 42, 52, 58, 61),
}
TEMPO = [
    (0, 77),
    (4, 80),
    (8, 82),
    (16, 84),
    (24, 81),
    (28, 76),
    (31, 79),
    (32, 86),
    (40, 89),
    (48, 85),
    (52, 82),
    (55, 68),
    (56, 78),
    (60, 81),
    (64, 78),
    (67, 69),
    (68, 64),
    (70, 55),
]
LENGTH = 72


def at(i, tick):
    return 4 * i + Fraction(str(tick)) / 4


def theme():
    out = []
    for i, bar in enumerate(MELODY):
        tick = 0
        for word in bar.split():
            code, duration = word.split(":")
            width = int(duration)
            if code != ".":
                pitch = int(code.rstrip("shb"))
                wire = next(j for j, p in enumerate((73, 66, 59, 53, 48, 40), 1) if pitch >= p)
                if code.endswith("h"):
                    wire = out[-1][2]
                if (i, tick) in [(2, 8), (10, 4)]:
                    wire = 3 if i == 2 else 2
                if i == 17:
                    wire = 4
                assert 0 <= pitch - OPEN[wire - 1] <= 19
                touch = 0.81 if tick == 0 or width >= 5 else 0.70 if tick % 2 == 0 else 0.60
                if i in (0, 1, 7, 14, 15, 17):
                    touch *= 0.88
                if i in (8, 10, 12):
                    touch *= 1.08
                gap = 0.045 if width == 1 else 0.068
                params = dict(string=wire, pick_hardness=0.57 if i < 8 else 0.65)
                if code.endswith("s"):
                    params.update(slide=-2.0, slide_time=0.106)
                if code.endswith("h"):
                    params.update(legato=True, source_gain_db=2.3)
                if code.endswith("b"):
                    # Whole-tone bend into F# or C#, with a held peak.
                    params.update(bend=2.0, bend_start=0.12, bend_time=0.39, vibrato=0.115, vibrato_delay=0.52)
                elif width >= 4:
                    params.update(
                        vibrato=0.074 if i != 17 else 0.116, vibrato_rate=4.82 if i < 8 else 5.19, vibrato_delay=0.24
                    )
                tone = Note(pitch, Fraction(width, 4) - Fraction(str(gap)), touch).param(**params)
                out.append((at(i, tick), tone, wire))
            tick += width
        assert tick == 16
    return place([(t, n) for t, n, _ in out], length=LENGTH)


def piano():
    events = []
    pedal = []
    for i, key in enumerate(CHART):
        _, root, fifth, third, top = HARMONY[key]
        if i in (0, 14):
            continue
        if i == 17:
            top = 66
        level = 0.43 if i < 8 else 0.49
        for k, p in enumerate([root, fifth, third]):
            events.append((4 * i + 0.023 * k, Note(p, 1.3 if i != 17 else 3.4, level - 0.045 * k)))
        if i in (1, 3, 7, 9, 13, 16, 17):
            events.append((4 * i + 2.03, Note(top, 1.27, level + 0.017)))
            if i not in (13, 17):
                events.append((4 * i + 2.77, Note(third, 0.51, level - 0.075)))
        elif i in (5, 8, 11, 12):
            events.append((4 * i + 2.48, Note(fifth, 0.65, level - 0.045)))
            events.append((4 * i + 3.04, Note(third, 0.53, level - 0.081)))
        pedal.extend([(4 * i + 0.11, 0.86), (4 * i + 3.75, 0.0)])
    room = Room(size=0.47, mix=0.135, decay=1.1, damp=0.56)
    voice = Piano.grand(register_model="balanced")
    return Track("piano", voice, pan=-0.31, gain=12.8, fx=(room,), sustain_pedal=pedal)(place(events, length=LENGTH))


def rhythm():
    bass = []
    kit = []

    def tap(i, t, key, v, **kw):
        kit.append((at(i, t), Note(GM_DRUMS[key], 0.14, v).param(sound=key, **kw)))

    for i, letter in enumerate(CHART):
        root = HARMONY[letter][0]
        if i < 2 or i == 14:
            continue
        if i == 17:
            bass.append((at(i, 0), Note(root, 3.8, 0.67)))
            tap(i, 0, "kick", 0.68)
            tap(i, 0, "crash", 0.32)
            break
        low = 0.7 if i < 8 else 0.76
        bass.append((at(i, 0), Note(root, 1.85, low)))
        if i not in (7, 13):
            bass.append((at(i, 8), Note(root + 7, 0.89, low * 0.8)))
            pickup = HARMONY[CHART[i + 1]][0]
            bass.append((at(i, 14), Note(pickup + (1 if root > pickup else -1), 0.43, low * 0.72)))
        tap(i, 0, "kick", low)
        if i in (2, 8, 12, 15):
            tap(i, 0, "crash", 0.39 if i != 8 else 0.51)
        if i not in (7, 13):
            tap(i, 8, "kick", 0.55)
            if i % 2 == 0:
                tap(i, 10, "kick", 0.46)
        for t in (4, 12):
            if t == 12 and i in (7, 13, 16):
                continue
            tap(i, t + 0.044, "snare" if 8 <= i <= 13 or i == 16 else "rim", 0.66 if i >= 8 else 0.5)
        for t in range(0, 12 if i in (7, 13, 16) else 16, 2):
            if t == 0 and i in (2, 8, 12, 15):
                continue
            if 8 <= i < 14:
                tap(i, t, "ride", 0.39 if t % 4 == 0 else 0.28, ride_position=0.75)
            else:
                tap(i, t, "hat", 0.37 if t % 4 == 0 else 0.25, hat_openness=0.15 if t != 14 else 0.32)
        if i in (7, 16):
            for t, drum in enumerate(("snare", "tom_hi", "tom_lo", "tom_floor"), 12):
                tap(i, t, drum, 0.43 + 0.072 * (t - 12))
        if i == 13:
            tap(i, 12, "tom_floor", 0.66)
    drums = RockKit(
        shell_model="studio",
        shell_overheads=0.57,
        shell_ambience=0.25,
        resonant_snare=True,
        wire_brightness=0.36,
        hat_model="plates",
        hat_color=0.24,
        cymbal_model="bronze",
    )
    return Track("bass", BassGuitar.articulated(tone=0.49), gain=-5.3)(place(bass, length=LENGTH)) | Track(
        "kit", drums, gain=-2.7
    )(place(kit, length=LENGTH))


def build(take):
    if take not in ("band", "wide", "round", "middle", "clean", "turbo", "solo", "hot"):
        raise ValueError("unknown NOTES_BLUE take")
    model = SingleCoilGuitar.round_pick if take == "round" else SingleCoilGuitar.wide_pick
    instrument = model(amplified=False, sympathetic=0.16)
    if take == "middle":
        # One global adjustment derived from the training set's median DI level.
        instrument = SingleCoilGuitar(
            amplified=False, pickup="middle", level=0.30 * 10 ** (-5.19563565 / 20), sympathetic=0.16
        )
    mode = take if take in ("turbo", "solo") else "normal"
    fx = (Cabinet(model="combo", room=0.0),)
    if take != "clean":
        fx = (PedalDrive.rodent(mode=mode, input_db=0.0 if take == "hot" else -23.0), *fx)
    if take == "band":
        ride = Fader(
            points=[
                (0, -2.8),
                (4, -1.7),
                (8, 0.4),
                (12, -1.0),
                (24, 0.5),
                (28, -0.6),
                (31, -3.0),
                (32, 0.7),
                (41, 1.2),
                (48, 0.8),
                (53, 0.0),
                (55, -2.4),
                (56, -3.0),
                (63, -0.9),
                (66, 0.7),
                (68, -0.6),
                (70, -1.2),
                (72, -6.0),
            ]
        )
        fx += (
            ride,
            Delay(time=0.75, mix=0.084, feedback=0.20, tone=2500),
            Room(size=0.63, decay=1.27, mix=0.165, damp=0.52),
        )
    music = Track(
        "guitar", instrument, gain=1.7 if take == "band" else 0.0, pan=0.12 if take == "band" else 0.0, fx=fx
    )(theme())
    if take == "band":
        music = music | piano() | rhythm()
    return Song(
        music,
        bpm=77,
        tempo=TEMPO,
        key="B minor",
        meter="4/4",
        sample_rate=44100,
        seed=719,
        title="Blue Hour",
        loudness=-21.5,
    )


song = build(os.environ.get("NOTES_BLUE", "band"))
