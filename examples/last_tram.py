"""Last Tram, an original electric trio in a slow 12/8.

NOTES_TRAM=band, clean, previous, drive or hand.
The isolated guitar masters are level matched. 'previous' changes the
source alone. 'hand' plays three closure times on each of three strings.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import BassGuitar, Cabinet, Delay, Note, PedalDrive, RockKit, Room, SingleCoilGuitar, Song, Track, place
from notes.ir import GM_DRUMS

TUNING = (64, 59, 55, 50, 45, 40)
# bar, eighth, pitch and gate in eighths. Guitar and bass share this clock.
ROOTS = (36, 41, 34, 39, 32, 38, 31, 31, 41, 34, 39, 32, 36, 41, 38, 31, 36)
TEMPO = [
    (0, 104),
    (6, 101),
    (12, 106),
    (36, 109),
    (45, 98),
    (48, 111),
    (66, 114),
    (72, 106),
    (84, 102),
    (90, 94),
    (95, 79),
    (96, 69),
]
CALL = [(0, 67, 2.52), (2.95, 70, 1.94), (5, 72, 3.8), (9, 70, 0.85), (10, 67, 1.56)]
ANSWER = [(0.02, 65, 4.62), (5, 68, 0.79), (6, 72, 2.68), (9, 75, 1.78), (11, 72, 0.86)]
LINES = [
    CALL,
    ANSWER,
    [(0, 69, 2.79), (3, 65, 1.82), (5, 62, 3.88), (10, 65, 1.76)],
    [(0, 67, 5.15), (8, 65, 0.93), (9, 63, 2.46)],
    [(0, 60, 2.4), (3, 63, 1.81), (5, 67, 3.81), (9, 68, 1.91), (11, 67, 0.83)],
    [(0.06, 65, 2.57), (3, 62, 4.7), (8, 65, 1.0), (9.1, 68, 2.64)],
    [(0, 67, 2.65), (3, 65, 0.91), (4, 62, 1.85), (6, 59, 3.41)],
    [(6, 62, 1.81), (8, 65, 1.0), (9.05, 67, 1.81), (11, 70, 0.81)],
    [(0, 72, 4.66), (5, 75, 0.86), (6, 77, 2.75), (9, 75, 1.76), (11, 72, 0.87)],
    [(0, 74, 2.75), (3, 72, 1.87), (5, 70, 1.0), (6.09, 65, 4.71)],
    [(0, 67, 1.76), (2, 70, 0.78), (3, 75, 2.8), (6, 77, 4.79)],
    [(0, 79, 2.87), (3, 77, 1.71), (5, 75, 1.0), (6.08, 72, 2.87), (9, 68, 2.62)],
    CALL,
    [(0, 65, 2.58), (3, 68, 1.74), (5, 72, 2.76), (8, 70, 0.83), (9, 68, 2.73)],
    [(0, 65, 2.41), (3, 62, 3.72), (8, 60, 0.85), (9, 62, 2.78)],
    [(0, 59, 2.82), (3, 62, 1.75), (5, 65, 2.84), (9, 71, 2.82)],
    [(0, 72, 9.13)],
]


def time_at(i, tick):
    return 6 * i + Fraction(str(tick)) / 2


def guitar():
    events = []
    slides = {(0, 0), (1, 6), (4, 0), (7, 6), (8, 0), (10, 3), (12, 0), (13, 5), (16, 0)}
    hammers = {(0, 5), (1, 11), (4, 11), (8, 6), (9, 5), (10, 2), (11, 3), (12, 5), (13, 9)}
    for bar, line in enumerate(LINES):
        gain = (0.94, 0.97, 0.98, 0.90, 0.96, 1.0, 0.92, 0.93, 1.02, 1.04, 1.08, 1.07, 1.02, 0.97, 0.89, 0.86, 0.9)[bar]
        for j, (k, p, span) in enumerate(line):
            string = 1 if p >= 74 else 2 if p >= 67 else 3 if p >= 61 else 4
            if (bar, k) == (1, 9):
                string = 2
            assert 0 <= p - TUNING[string - 1] <= 17
            v = (0.78 if j == 0 else 0.76 if span > 2.5 else 0.65) * gain
            params = dict(string=string)
            if (bar, k) in slides:
                params.update(slide=-2.0, slide_time=0.088)
            if (bar, k) in hammers:
                params.update(legato=True, source_gain_db=2.6)
            if (bar, k) == (10, 6):
                params.update(bend=2.0, bend_start=0.12, bend_time=0.39, vibrato=0.097, vibrato_delay=0.56)
            elif span >= 3.0:
                params.update(vibrato=0.093 if bar != 16 else 0.069, vibrato_delay=0.32)
            note = Note(p, Fraction(str(span)) / 2, v).param(**params)
            events.append((time_at(bar, k), note))
    return place(events, length=102)


def rhythm():
    bass, drums = [], []
    for i, base in enumerate(ROOTS):
        if i < 2:
            continue

        def hit(k, name, v, *, bar=i, **motion):
            note = Note(GM_DRUMS[name], 0.12, v).param(sound=name, **motion)
            drums.append((time_at(bar, k), note))

        if i == 16:
            bass.append((96, Note(36, 4.65, 0.66)))
            hit(0, "kick", 0.6)
            hit(0, "crash", 0.46)
            break
        fifth = base + 6 if i in (5, 14) else base + 7
        approach = ROOTS[i + 1] + (1 if ROOTS[i + 1] < base else -1)
        line = [(0, base, 4.54, 0.73), (5, fifth, 0.78, 0.54), (6, base, 3.6, 0.65), (11, approach, 0.78, 0.52)]
        if i in (3, 6, 9, 13, 15):
            line = [(0, base, 5.46, 0.7), (6, fifth, 2.76, 0.66), (9, approach, 1.81, 0.58)]
        if i == 7:
            line = [
                (0, 31, 1.7, 0.74),
                (2, 34, 0.86, 0.63),
                (3, 35, 1.71, 0.69),
                (5, 38, 0.85, 0.66),
                (6, 41, 1.58, 0.72),
                (8, 38, 0.84, 0.63),
                (9, 35, 1.9, 0.68),
            ]
        if i == 11:
            line = [
                (0, 32, 3.8, 0.72),
                (5, 39, 0.73, 0.6),
                (6, 44, 2.56, 0.74),
                (9, 39, 1.17, 0.57),
                (11, 35, 0.76, 0.58),
            ]
        for t, p, size, v in line:
            tone = Note(p, Fraction(str(size)) / 2, v).param(technique="mute" if size < 1.0 else "finger")
            bass.append((time_at(i, t), tone))
        hit(0, "kick", 0.73 if i < 8 else 0.8)
        if i in (2, 8, 12):
            hit(0, "crash", 0.42 if i == 2 else 0.57)
        if i not in (7, 15):
            hit(6, "kick", 0.66)
        if i in (4, 8, 10, 12):
            hit(5, "kick", 0.51)
        fill = i in (7, 11, 15)
        for k in (3, 9):
            if k == 9 and fill:
                continue
            hit(k + 0.061, "snare" if 8 <= i <= 13 else "rim", 0.73 if 8 <= i <= 13 else 0.57)
        if i != 7:
            for k in (0, 2, 3, 5, 6, 8, 9, 11):
                if (k == 0 and i in (2, 8, 12)) or (k >= 9 and fill):
                    continue
                if 8 <= i < 12:
                    hit(k, "ride", 0.48 if k % 3 == 0 else 0.36, ride_position=0.72)
                else:
                    hit(k, "hat", 0.46 if k % 3 == 0 else 0.31, hat_openness=0.22 if k == 11 else 0.075)
        if fill:
            for j, name in enumerate(("tom_hi", "tom_mid", "tom_lo")):
                hit(9 + j, name, 0.51 + 0.065 * j)
    return place(bass, length=102), place(drums, length=102)


def hand():
    events = []
    for i, (string, fret) in enumerate(((4, 5), (3, 5), (2, 8))):
        for j, seconds in enumerate((0.045, 0.108, 0.216)):
            p = TUNING[string - 1] + fret
            note = Note(p, 1.0, 0.68).param(string=string, palm_mute=True, palm_close=seconds)
            events.append((3.75 * i + 1.25 * j, note))
    voice = SingleCoilGuitar.nickel_neck(amplified=False)
    return Song(
        Track("neck", voice)(place(events, length=12)),
        title="Closing the hand",
        bpm=75,
        sample_rate=44100,
        seed=738,
        loudness=-24.0,
    )


def build(mode="band"):
    if mode == "hand":
        return hand()
    if mode not in ("band", "clean", "previous", "drive"):
        raise ValueError("unknown NOTES_TRAM setting")
    source = SingleCoilGuitar.nickel_neck(amplified=False)
    if mode == "previous":
        source = SingleCoilGuitar(pickup="neck", amplified=False, palm_model="contact")
    fx = (Cabinet(model="practice", room=0.0), Room.combo_mic())
    if mode == "drive":
        fx = (PedalDrive.rodent(0.54, 0.65), *fx)
    if mode == "band":
        fx = (
            fx[0],
            Delay(time=0.75, feedback=0.20, mix=0.10, tone=2500),
            Room(size=0.56, decay=0.89, damp=0.58, mix=0.13),
        )
    lead = Track("neck", source, gain=16.0 if mode == "band" else 0.0, fx=fx)(guitar())
    music = lead
    if mode == "band":
        low, beat = rhythm()
        kit = RockKit(
            cymbal_model="bronze",
            hat_model="plates",
            hat_color=0.33,
            resonant_snare=True,
            wire_brightness=0.42,
            rimshot=0.1,
            click=0.35,
        )
        music = (
            music
            | Track("bass", BassGuitar.articulated(tone=0.54), gain=-5.0)(low)
            | Track("kit", kit, gain=-3.0)(beat)
        )
    return Song(
        music,
        title="Last Tram",
        key="C minor",
        meter="12/8",
        bpm=104,
        tempo=TEMPO,
        sample_rate=44100,
        seed=736,
        loudness=-22.0,
    )


song = build(os.environ.get("NOTES_TRAM", "band"))
