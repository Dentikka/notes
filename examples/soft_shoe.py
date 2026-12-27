"""Soft Shoe. A 12/8 bass feature for a trio, in F sharp minor."""

import json
import os
from fractions import Fraction
from pathlib import Path

from notes import BassGuitar, Fader, Note, RockKit, Room, SingleCoilGuitar, Song, Track, place
from notes.ir.gm import GM_DRUMS

# Four dotted-quarter beats per bar. The bass moves back and forth
# between a low call and a short answer above the fifth.
CHART = tuple("FFFBBBFFDXFXFFBBDAEXFBXF")
LENGTH = 6 * len(CHART)
CHORDS = {
    "F": (30, 33, 37, 40, (57, 64, 68)),
    "B": (35, 38, 42, 45, (57, 62, 66)),
    "X": (37, 41, 44, 47, (59, 65, 68)),
    "D": (38, 42, 45, 49, (57, 61, 66)),
    "A": (33, 37, 40, 44, (56, 61, 64)),
    "E": (28, 32, 35, 38, (56, 62, 66)),
}
TEMPO = [
    (0, 141),
    (12, 144),
    (24, 147),
    (44, 144),
    (48, 140),
    (66, 136),
    (72, 148),
    (96, 145),
    (114, 147),
    (120, 142),
    (132, 139),
    (137, 124),
    (141, 110),
]
TAKES = ("trio", "previous", "solo", "fixed", "dual", "plain")


def stamp(bar, tick, delay=0):
    return Fraction(bar * 600 + tick * 50 + delay, 100)


def bass_part():
    notes = []
    for bar, s in enumerate(CHART):
        root, third, fifth, seventh, _ = CHORDS[s]
        octave = root + 12
        mode = "finger"
        if bar in (2, 3, 6, 7):
            mode = "mute"
        if bar in (4, 5, 8, 9, 10, 11, 22):
            mode = "pick"
        if bar in (12, 13, 14, 15):
            mode = "thumb"
        last = CHORDS[CHART[(bar + 1) % len(CHART)]][0]
        if bar == 23:
            plan = [(0, 30, 5, 0.84), (6, 37, 1, 0.62), (8, 40, 1, 0.58), (9, 42, 3, 0.72)]
        elif bar in (1, 5, 13, 21):
            plan = [
                (0, octave, 2, 0.75),
                (3, seventh, 1, 0.6),
                (4, fifth, 1, 0.66),
                (5, third, 1, 0.62),
                (6, root, 3, 0.83),
                (10, third, 1, 0.57),
                (11, fifth, 1, 0.64),
            ]
        elif bar in (3, 7, 11, 15, 19, 22):
            plan = [
                (0, root, 2, 0.76),
                (2, root, 1, 0.46),
                (3, fifth, 2, 0.74),
                (6, octave, 2, 0.78),
                (8, seventh, 1, 0.61),
                (9, fifth, 1, 0.64),
                (11, last - 1, 1, 0.57),
            ]
            if bar in (11, 22):
                plan = plan[:4] + [(9, 41, 1, 0.67)]
        elif 16 <= bar <= 18:
            plan = [(0, root, 3, 0.72), (3, third, 2, 0.6), (6, fifth, 3, 0.695), (9, seventh, 2, 0.59)]
        elif bar in (8, 9):
            plan = [(0, root, 4, 0.78), (5, fifth, 1, 0.57), (6, octave, 3, 0.76), (10, seventh, 2, 0.66)]
        elif bar == 10:
            plan = [
                (0, 42, 2, 0.76),
                (2, 45, 1, 0.6),
                (3, 47, 2, 0.72),
                (5, 45, 1, 0.62),
                (6, 42, 3, 0.79),
                (9, 40, 2, 0.63),
            ]
        else:
            plan = [
                (0, root, 2, 0.83),
                (2, fifth, 1, 0.62),
                (3, seventh, 2, 0.69),
                (5, octave, 3, 0.79),
                (9, fifth, 1, 0.64),
                (11, third, 1, 0.56),
            ]
        for tick, pitch, span, velocity in plan:
            style = mode
            if mode == "thumb" and pitch >= seventh:
                style = "pop"
            if velocity < 0.51:
                style = "mute"
            string = 4 if pitch < 35 else 3 if pitch < 40 else 2 if pitch < 45 else 1
            sustain = 0.9 if span >= 3 else 0.82 if span == 2 else 0.68
            if style == "mute":
                sustain = 0.76
            if bar == 23 and tick == 9:
                sustain = 0.99
            n = Note(pitch, Fraction(str(round(span * 0.5 * sustain, 3))), velocity).param(
                string=string, technique=style
            )
            if (bar, tick) in ((0, 5), (8, 0), (10, 0), (16, 0), (20, 5)):
                n = n.slide(-2.0, 0.069)
            if (bar, tick) in ((1, 3), (10, 3), (10, 5)):
                n = n.param(legato=True)
            notes.append((stamp(bar, tick, 1 if tick % 3 == 2 else 0), n))
    return place(notes, length=LENGTH)


def comp():
    notes = []
    # Only one answer at a time. Leave the first, twelfth and thirteenth
    # bars entirely to the bass and let the guitar take four bars later.
    lines = {
        1: [(8, 61, 1), (9, 64, 1), (10, 66, 2)],
        3: [(5, 62, 1), (6, 66, 2), (8, 69, 1), (9, 66, 3)],
        6: [(7, 69, 1), (8, 68, 1), (9, 66, 3)],
        7: [(2, 61, 1), (3, 64, 2), (5, 66, 1), (6, 69, 3), (10, 68, 1), (11, 66, 1)],
        8: [(0, 66, 4), (5, 64, 1), (6, 62, 4)],
        9: [(0, 61, 3), (5, 59, 1), (6, 56, 4)],
        10: [(8, 57, 1), (9, 61, 2), (11, 64, 1)],
        16: [(0, 66, 3), (3, 69, 2), (5, 73, 1), (6, 76, 3), (9, 74, 2), (11, 73, 1)],
        17: [(0, 71, 2), (2, 69, 1), (3, 64, 4), (8, 61, 1), (9, 64, 3)],
        18: [(0, 68, 3), (3, 71, 1), (4, 73, 1), (5, 71, 1), (6, 68, 4), (11, 66, 1)],
        19: [(0, 65, 3), (3, 68, 2), (5, 71, 1), (6, 73, 3)],
        20: [(8, 69, 1), (9, 68, 1), (10, 66, 2)],
        21: [(8, 66, 1), (9, 62, 1), (10, 59, 2)],
        22: [(0, 56, 2), (2, 59, 1), (3, 61, 3), (6, 65, 2)],
    }
    for bar, line in lines.items():
        for tick, pitch, size in line:
            wire = 1 if pitch >= 69 else 2 if pitch >= 61 else 3
            params = dict(string=wire, pick_hardness=0.46)
            if size >= 3:
                params.update(vibrato=0.076, vibrato_rate=5.1, vibrato_delay=0.22)
            if (bar, tick) in ((7, 6), (16, 0), (18, 3), (19, 6)):
                params.update(slide=-1.0, slide_time=0.05)
            if (bar, tick) in ((16, 9), (18, 4), (18, 5)):
                params.update(legato=True)
            vel = (0.77 if not tick % 3 else 0.645) * (0.91 if bar < 16 else 1.0)
            n = Note(pitch, Fraction(50 * size - 9, 100), vel).param(**params)
            notes.append((stamp(bar, tick, 3), n))
    for bar in (2, 4, 5, 13, 14, 15, 23):
        chord = CHORDS[CHART[bar]][-1]
        for tick in (0, 9) if bar == 23 else (3, 8) if bar % 2 else (2, 6, 9):
            for j, p in enumerate(chord):
                gain = 0.52 + 0.045 * j
                width = 1.28 if bar == 23 else 0.37 if tick % 3 else 0.58
                n = Note(p, Fraction(str(width)), gain).param(string=3 - j, pick_hardness=0.42)
                notes.append((stamp(bar, tick, 2 * j), n))
    return place(notes, length=LENGTH)


def drums():
    hits = []

    def hit(bar, tick, sound, touch, lag=0, **params):
        item = Note(GM_DRUMS[sound], 0.0625, touch).param(sound=sound, **params)
        hits.append((stamp(bar, tick, lag), item))

    for bar in range(1, len(CHART)):
        if bar in (11, 12):
            continue
        if bar == 1:
            hit(bar, 9, "pedal_hat", 0.54)
            continue
        if bar == 23:
            hit(bar, 0, "kick", 0.84)
            hit(bar, 0, "crash", 0.50)
            hit(bar, 9, "kick", 0.65)
            hit(bar, 9, "pedal_hat", 0.54)
            continue
        if bar in (4, 13, 16, 20):
            hit(bar, 0, "crash", 0.47)
        for t in (0, 5, 8) if bar % 2 == 0 else (0, 6, 11):
            hit(bar, t, "kick", 0.78 if t == 0 else 0.60 if t == 11 else 0.69)
        for t in (3, 9):
            hit(bar, t, "rim" if bar < 8 or 16 <= bar < 20 else "snare", 0.635 if t == 3 else 0.702, 2)
        if bar in (3, 7, 10, 15, 19, 22):
            for j, drum in enumerate(("snare", "tom_mid", "tom_lo")):
                if bar == 22 and j > 0:
                    continue
                hit(bar, 9 + j, drum, 0.38 + 0.13 * j, 16 if j == 0 else 0)
        elif bar % 2:
            hit(bar, 7, "snare", 0.265, 1)
        for t in (0, 2, 3, 5, 6, 8, 9, 11):
            if t == 0 and bar in (4, 13, 16, 20) or bar == 22 and t >= 9:
                continue
            if 8 <= bar < 11 or 16 <= bar < 20:
                hit(bar, t, "ride", 0.39 if t % 3 == 0 else 0.26, ride_position=0.64)
            else:
                hit(bar, t, "hat", 0.53 if t % 3 == 0 else 0.315, hat_openness=0.41 if t == 11 else 0.12)
    return place(hits, length=LENGTH)


def build(take, profiles=None):
    if take not in TAKES:
        raise ValueError(take)
    profile = ()
    if profiles and take != "plain":
        setting = "eq2" if take == "dual" else "eq3"
        data = json.loads((Path(profiles) / f"{setting}-profile.json").read_text())
        profile = data["profiles"]["1"]
    model = "fixed" if take in ("previous", "fixed") else "travel"
    bass = BassGuitar.studio(bass_profile=profile, strike_model=model)
    fader = Fader(
        points=[
            (0, -0.7),
            (12, 0.6),
            (24, -0.25),
            (48, -0.4),
            (65, 0.6),
            (72, -0.3),
            (88, 0.45),
            (96, -0.7),
            (117, -0.9),
            (120, 0.55),
            (137, 0.2),
            (144, -1.0),
        ]
    )
    music = Track("bass", bass, gain=-1.5, fx=(fader,))(bass_part())
    if take in ("trio", "previous"):
        kit = RockKit(
            shell_model="studio",
            shell_overheads=0.57,
            shell_ambience=0.25,
            resonant_snare=True,
            wire_brightness=0.29,
            hat_model="plates",
            hat_color=0.23,
            cymbal_model="bronze",
        )
        guitar = SingleCoilGuitar.flatwound(drive=0.2, tone=0.37, pick_hardness=0.48)
        music = music | Track("drums", kit, gain=-2.0)(drums())
        music = music | Track(
            "guitar", guitar, gain=12.8, pan=0.128, fx=(Room(size=0.47, decay=0.82, mix=0.158, damp=0.64),)
        )(comp())
    return Song(
        music,
        title="Soft Shoe",
        bpm=141,
        tempo=TEMPO,
        meter="12/8",
        key="F# minor",
        seed=682,
        sample_rate=44100,
        loudness=-23.0,
    )


song = build(os.environ.get("NOTES_SHOE", "trio"), os.environ.get("NOTES_SHOE_PROFILES"))
