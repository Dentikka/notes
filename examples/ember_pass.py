"""Ember Pass. One melody crosses seven procedural instruments in 6/8.

NOTES_PASS=band for the full arrangement. room, close and previous isolate
the exact same drum performance. Levels, tempo and accents match.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import (
    BassGuitar,
    Cello,
    Note,
    PedalDrive,
    Piano,
    RockKit,
    Room,
    SingleCoilGuitar,
    Song,
    SteelGuitar,
    Track,
    Violin,
    cat,
    place,
    stack,
    strum,
)
from notes.ir import GM_DRUMS

# Four bars of shell calls. Eight-bar answers over the same bass motion.
CHART = "eCeBeCDGaeBeeCDGaeBeGDCBeCDGaeBeCaBee"
ROOT = {"e": 28, "C": 36, "D": 38, "G": 31, "a": 33, "B": 35}
X = None
GRIP = {
    "e": (0, 2, 2, 0, 0, 0),
    "C": (X, 3, 2, 0, 1, 0),
    "D": (X, X, 0, 2, 3, 2),
    "G": (3, 2, 0, 0, 0, 3),
    "a": (X, 0, 2, 2, 1, 0),
    "B": (X, 2, 1, 2, 0, 2),
}
# Eighth-note units. Accents on the first and fourth eighths.
THEME = [
    [(52, 1), (55, 1), (59, 1), (62, 2), (59, 1)],
    [(60, 3), (55, 2), (52, 1)],
    [(50, 2), (54, 1), (57, 2), (60, 1)],
    [(59, 3), (57, 2), (55, 1)],
    [(57, 1), (60, 1), (64, 1), (65, 2), (64, 1)],
    [(59, 2), (55, 1), (52, 3)],
    [(54, 2), (57, 1), (59, 1), (54, 1), (51, 1)],
    [(52, 5), (47, 1)],
]
ARCH = [
    THEME[0],
    THEME[1],
    [(54, 1), (57, 1), (60, 1), (62, 2), (64, 1)],
    [(67, 3), (66, 1), (64, 1), (62, 1)],
    [(60, 2), (64, 1), (69, 2), (67, 1)],
    [(64, 3), (59, 2), (55, 1)],
    [(54, 1), (57, 1), (59, 1), (63, 2), (66, 1)],
    [(64, 6)],
]
LENGTH = 3 * len(CHART)
TEMPO = [
    (0, 96),
    (6, 101),
    (12, 106),
    (24, 109),
    (33, 99),
    (36, 111),
    (48, 115),
    (57, 100),
    (60, 88),
    (66, 92),
    (69, 84),
    (72, 109),
    (84, 117),
    (93, 110),
    (96, 106),
    (102, 93),
    (104, 79),
    (108, 67),
]


def beat(bar, tick):
    return 3 * bar + Fraction(str(tick)) / 2


def drum_part():
    sounds = []

    def tap(i, t, key, v, gate=0.15, **kw):
        n = Note(GM_DRUMS[key], gate, v).param(sound=key, **kw)
        sounds.append((beat(i, t), n))

    def fall(i, offset, power):
        for j, key in enumerate(("tom_hi", "tom_mid", "tom_lo", "tom_floor")):
            tap(i, offset + j * 0.5, key, power * (0.72, 0.8, 0.91, 1.0)[j])

    for i in [0, 2]:
        weight = 0.78 if i == 0 else 0.96
        tap(i, 0, "tom_floor", 0.87 * weight)
        tap(i, 2, "tom_hi", 0.53 * weight)
        tap(i, 3, "tom_mid", 0.83 * weight)
        tap(i, 4.52, "tom_lo", 0.62 * weight)
        tap(i, 5, "tom_floor", 0.68 * weight)
    tap(1, 0, "kick", 0.74)
    tap(1, 1, "tom_mid", 0.44)
    tap(1, 2, "tom_mid", 0.55)
    tap(1, 3, "tom_hi", 0.73)
    tap(1, 5.04, "tom_lo", 0.56)
    tap(3, 0, "kick", 0.84)
    tap(3, 1.98, "tom_floor", 0.62)
    fall(3, 3, 0.91)
    for i in range(4, len(CHART)):
        if 20 <= i <= 22:
            continue
        if i == 23:
            tap(i, 2, "tom_floor", 0.33)
            fall(i, 4, 0.78)
            continue
        if i == 36:
            tap(i, 0, "kick", 0.81)
            tap(i, 0, "tom_floor", 0.69)
            tap(i, 0, "crash", 0.65)
            break
        if i >= 32:
            tap(i, 0, "tom_floor", 0.8 - (i - 32) * 0.09)
            if i == 35:
                continue
            tap(i, 2, "tom_hi", 0.43)
            tap(i, 3, "tom_mid", 0.65)
            if i == 34:
                fall(i, 4, 0.8)
            continue
        quiet = i < 8
        fill = i in (7, 11, 15, 19, 27, 31)
        first = i in (12, 16, 24, 28)
        tap(i, 0, "kick", 0.68 if quiet else 0.85)
        if quiet:
            tap(i, 3, "tom_lo" if i % 2 else "tom_floor", 0.54)
            if i in (5, 6):
                tap(i, 5, "tom_mid", 0.36)
        else:
            tap(i, 3.027, "snare", 0.61 if i < 12 else 0.79)
            if i in (8, 10, 12, 16, 18, 24, 26, 28, 30):
                tap(i, 2, "kick", 0.68)
            if i % 2 and not fill:
                tap(i, 4.53, "kick", 0.67)
            if first:
                tap(i, 0, "crash", 0.58 if i < 24 else 0.67)
            for k in range(6):
                if (first and not k) or (fill and k >= 4):
                    continue
                v = 0.52 if k in (0, 3) else 0.34 if k in (1, 4) else 0.4
                if 16 <= i < 20 or i >= 28:
                    tap(i, k, "ride", v, ride_position=0.64)
                else:
                    tap(i, k, "hat", v, hat_openness=0.33 if k == 5 and i % 2 else 0.10)
        if fill:
            if i in (11, 19, 31):
                fall(i, 4, 0.92 if i != 19 else 0.73)
            else:
                tap(i, 4, "tom_mid", 0.6)
                tap(i, 5, "tom_lo", 0.71)
    return place(sounds, length=LENGTH)


def bows():
    parts = [[], []]

    def bow(first, line, voice, transpose, strength):
        phrase = []
        key = f"bow-{first}-{voice}"
        for i, bar in enumerate(line):
            tick = 0
            for pitch, size in bar:
                v = strength * (1.0 if tick == 0 else 0.94 if tick == 3 else 0.82)
                tone = Note(pitch + transpose, Fraction(size, 2), v)
                if (i > 0 and tick == 0) or (tick == 3 and len(bar) >= 4):
                    tone = tone.rebow(key, brake=0.063, recovery=0.079, residual_db=-14.0)
                phrase.append(tone)
                tick += size
            assert tick == 6
        notes = cat(phrase).slur(key, transition=0.016, dip_db=3.4, dip_time=0.068)
        down = -14.0 if first >= 32 else -3.1
        parts[voice].append((3 * first, notes.bow_dynamics([(0.0, -2.0), (0.31, 0.9), (0.66, 2.4), (1.0, down)])))

    bow(4, THEME[:4], 0, 0, 0.68)
    bow(8, THEME[4:], 0, 0, 0.71)
    bow(12, THEME[:4], 1, 12, 0.66)
    bow(16, [[(57, 6)], [(55, 6)], [(54, 3), (51, 3)], [(52, 6)]], 0, 0, 0.43)
    bow(24, ARCH[:4], 1, 12, 0.73)
    bow(28, [[(57, 3), (60, 3)], [(59, 6)], [(54, 3), (51, 3)], [(52, 6)]], 0, 0, 0.47)
    bow(32, [[(60, 3), (55, 3)], [(57, 3), (60, 3)], [(59, 3), (54, 2), (51, 1)], [(52, 6)]], 0, 0, 0.65)
    bow(36, [[(40, 6)]], 0, 0, 0.52)
    room = Room(size=0.55, decay=1.05, mix=0.135, damp=0.57)
    cello = Cello.stopped(vibrato=0.076, bow_noise=0.02, pressure=0.49, bow_noise_lowpass=4200.0)
    violin = Violin(vibrato=0.095, vibrato_rate=5.38, pressure=0.47, bow_noise=0.015, bow_noise_lowpass=4800.0)
    return Track("cello", cello, pan=0.14, gain=-6.1, fx=(room,))(place(parts[0], length=LENGTH)) | Track(
        "violin", violin, pan=-0.16, gain=-5.7, fx=(room,)
    )(place(parts[1], length=LENGTH))


def strings():
    low, steel, electric = [], [], []
    tuning = (40, 45, 50, 55, 59, 64)
    for i, letter in enumerate(CHART):
        root = ROOT[letter]
        if 8 <= i < 20 or 24 <= i < 32 or i == 36:
            pattern = [(0, root, 2.7, 0.76)]
            if i != 36:
                pattern = [(0, root, 1.24, 0.8), (3, root + 7, 0.89, 0.65)]
                if i % 2 and i not in (11, 19, 31):
                    pattern.append((5, root + 12, 0.35, 0.55))
            for t, p, g, v in pattern:
                low.append((beat(i, t), Note(p, g, v).param(technique="finger")))
        if i in (0, 1) or 20 <= i < 24:
            continue
        shape = GRIP[letter]
        if i < 12 or i >= 32:
            order = [j for j, f in enumerate(shape) if f is not None]
            arpeggio = [order[0], order[-3], order[-2], 5, order[-2], order[-3]]
            if i == 36:
                steel.append((beat(i, 0), strum(shape, 2.92, vel=0.5, spread=0.14)))
                continue
            for j, string in enumerate(arpeggio):
                if j >= 4 and i in (3, 7, 11, 34, 35):
                    continue
                tone = Note(
                    tuning[string] + shape[string], 0.81 if j < 5 else 0.41, 0.62 if j in (0, 3) else 0.49
                ).param(string=6 - string, source_gain_db=1.6)
                steel.append((beat(i, j), tone))
        elif 12 <= i < 16 or 24 <= i < 28:
            for t, level in [(0, 0.65), (3, 0.54)]:
                stroke = strum(shape, 1.25, vel=level, spread=0.062).param(source_gain_db=-2.7)
                steel.append((beat(i, t), stroke))
    for i, line in [(16, THEME[4:]), (28, ARCH[4:])]:
        for j, bar in enumerate(line):
            t = 0
            for p, size in bar:
                pitch = p + 12
                string = 1 if pitch >= 73 else 2 if pitch >= 65 else 3
                if i == 28 and j == 0 and t == 3:
                    pitch -= 2
                motion = dict(string=string)
                if i == 28 and j == 0 and t == 3:
                    motion.update(bend=2.0, bend_time=0.22)
                elif size >= 2:
                    motion.update(vibrato=0.105, vibrato_delay=0.19)
                if j == 0 and t == 0:
                    motion.update(slide=-2.0, slide_time=0.073)
                g = Fraction(size, 2) - Fraction(1, 38)
                electric.append((beat(i + j, t), Note(pitch, g, 0.82 if t == 0 else 0.72).param(**motion)))
                t += size
    for i in [12, 13, 14, 15, 24, 25, 26, 27]:
        root = ROOT[CHART[i]] + 12
        string = 6 if root < 45 else 5
        for tick in (0, 3):
            n = Note(root, 1.07, 0.62).param(string=string, palm_mute=True, source_gain_db=-9.5)
            electric.append((beat(i, tick), n))
    stage = PedalDrive.rodent(0.59, 0.65)
    lead = SingleCoilGuitar.flatwound(
        drive_stage=stage, pick_hardness=0.56, tone=0.38, sympathetic=0.65, palm_model="contact"
    )
    return stack(
        (
            Track("bass", BassGuitar.articulated(tone=0.54, sympathetic=0.85), gain=-5.5)(place(low, length=LENGTH)),
            Track(
                "steel",
                SteelGuitar(attack="prepared", pick_hardness=0.41, sympathetic=0.75),
                pan=-0.29,
                gain=-1.5,
                fx=(Room(decay=0.55, mix=0.13),),
            )(place(steel, length=LENGTH)),
            Track("electric", lead, pan=0.08, gain=-0.6, fx=(Room(decay=0.73, damp=0.48, mix=0.135),))(
                place(electric, length=LENGTH)
            ),
        )
    )


def piano():
    events, pedal = [], []
    line = [
        [(71, 2), (74, 1), (79, 2), (78, 1)],
        [(76, 2), (74, 1), (69, 3)],
        [(72, 2), (67, 1), (64, 1), (67, 1), (72, 1)],
        [(71, 2), (69, 1), (66, 2), (63, 1)],
    ]
    for i in [0, 1, 2, 3, 20, 21, 22, 23, 32, 33, 34, 35, 36]:
        t = 3 * i
        chord = CHART[i]
        root = ROOT[chord] + 12
        v = 0.55 if i < 4 else 0.61 if i < 24 else 0.46
        events.append((t, Note(root, 1.93, v)))
        events.append((t + 0.034, Note(root + 7, 1.82, 0.81 * v)))
        if 20 <= i < 24:
            tick = 0
            for p, size in line[i - 20]:
                events.append((beat(i, tick) + 0.03, Note(p, size / 2 - 0.078, 0.74 if not tick else 0.64)))
                tick += size
        elif i >= 32 or i < 2:
            top = {"e": 67, "C": 64, "a": 69, "B": 63}[chord]
            events.append((t + 0.12, Note(top, 2.55, 0.59 if i != 36 else 0.42)))
        pedal.extend(((t + 0.095, 0.86), (t + 2.86, 0.0)))
    model = Piano.grand(register_model="balanced")
    return Track("piano", model, gain=15.5, pan=0.12, fx=(Room(decay=0.8, mix=0.11),), sustain_pedal=pedal)(
        place(events, length=LENGTH)
    )


def build(mode="band"):
    if mode not in ("band", "close", "room", "previous"):
        raise ValueError("unknown NOTES_PASS setting")
    live = mode in ("band", "room")
    kit = RockKit(
        shell_model="legacy" if mode == "previous" else "studio",
        shell_overheads=0.57 if live else 0.0,
        shell_ambience=0.23 if live else 0.0,
        resonant_snare=True,
        wire_brightness=0.42,
        rimshot=0.13,
        hat_model="plates",
        hat_color=0.29,
        cymbal_model="bronze",
    )
    music = Track("kit", kit, gain=-0.7)(drum_part())
    if mode == "band":
        music = music | bows() | strings() | piano()
    return Song(
        music,
        bpm=96,
        tempo=TEMPO,
        meter="6/8",
        key="E minor",
        seed=834,
        title="Ember Pass",
        sample_rate=44100,
        loudness=-22.5,
    )


song = build(os.environ.get("NOTES_PASS", "band"))
