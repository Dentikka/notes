"""Tide Lines. A chamber duet in C minor for cello and violin.

NOTES_TIDE = duet, previous, dry, dry_old, cello, cello_old, violin,
violin_old, or surface. The two players share a single tempo map.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import Cello, Note, Room, Song, Track, Violin, cat, place

# Two bars per line. Each event gives the pitch and duration in eighths.
# '+' marks a bow reversal. Violin fingerings keep the dark low-register
# answer on the G string until the phrase opens up.
CELLO = [
    "48/3 51/1 55/2 +58/3 56/1 55/2",
    "44/6 +43/4 47/2",
    "48/4 55/2 +46/3 53/3",
    "41/3 48/3 +43/4 50/2",
    "51/4 58/2 +50/3 46/3",
    "48/6 +44/4 51/2",
    "41/4 48/2 +38/3 45/3",
    "43/3 50/1 55/2 +59/4 55/2",
    "60/3 58/1 55/2 +51/2 53/2 55/2",
    "56/4 55/2 +53/3 51/1 50/2",
    "44/3 51/3 +46/3 53/3",
    "48/4 55/2 +41/4 48/2",
    "43/4 50/2 +43/3 47/1 50/2",
    "48/6 +36/6",
]
VIOLIN = [
    "",
    "D67/3 D63/1 G60/2 +G62/3 G65/1 G59/2",
    "G60/2 D63/1 D67/3 +D65/4 D62/2",
    "D68/2 D67/1 D65/3 +G62/3 G59/1 G55/2",
    "D67/3 D65/1 D63/2 +D65/3 D62/1 G58/2",
    "G60/3 D63/1 D67/2 +A72/3 A70/1 D68/2",
    "A72/2 D68/2 D65/2 +D66/3 A69/1 A72/2",
    "A71/6 +A74/3 A72/1 A71/2",
    "A72/6 +D67/6",
    "",
    "A72/3 A75/1 E79/2 +E82/3 E80/1 E77/2",
    "E79/3 A75/1 A72/2 +A72/3 D68/1 D65/2",
    "D67/2 D65/1 D62/3 +D65/3 D62/1 G59/2",
    "G60/3 D63/1 D67/2 +D64/6",
]
ENERGY = [
    (0.57, 0.0),
    (0.39, 0.55),
    (0.47, 0.59),
    (0.48, 0.57),
    (0.54, 0.65),
    (0.49, 0.70),
    (0.53, 0.73),
    (0.63, 0.69),
    (0.70, 0.42),
    (0.62, 0.0),
    (0.60, 0.78),
    (0.53, 0.72),
    (0.43, 0.58),
    (0.46, 0.51),
]
TEMPO = [
    (0, 74),
    (3, 77),
    (6, 79),
    (12, 82),
    (18, 84),
    (22, 74),
    (24, 84),
    (30, 87),
    (36, 89),
    (42, 82),
    (46, 73),
    (48, 75),
    (54, 77),
    (58, 68),
    (60, 83),
    (63, 88),
    (66, 84),
    (70, 79),
    (72, 73),
    (76, 68),
    (78, 64),
    (81, 54),
]
LENGTH = 6 * len(CELLO)


def line(high):
    phrases = []
    for i, words in enumerate(VIOLIN if high else CELLO):
        if not words:
            continue
        weight = ENERGY[i][int(high)]
        name = f"phrase-{int(high)}-{i}"
        notes = []
        tick = 0
        for word in words.split():
            code, duration = word.lstrip("+").split("/")
            width = int(duration)
            midi = int(code[1:] if high else code)
            strength = 1.0 if tick == 0 else 0.96 if tick == 6 else 0.87 if width == 1 else 0.91
            item = Note(midi, Fraction(width, 2), weight * strength)
            if high:
                item = item.param(violin_string=code[0])
            if word.startswith("+"):
                # Keep the bow in motion on the rise. Broader reversals
                # at the two returns, with space for the final C.
                breadth = 0.57 if i in (5, 6, 10, 11) else 1.18 if i in (8, 13) else 0.85
                item = item.rebow(
                    name,
                    brake=0.069 * breadth,
                    recovery=0.11 * breadth,
                    residual_db=-10.0 if i in (8, 13) else -13.0,
                    pause=0.02 if i == 13 else 0.0,
                )
            notes.append(item)
            tick += width
        assert tick == 12
        phrase = cat(notes).slur(name, transition=0.022 if high else 0.034, dip_db=2.0, dip_time=0.059)
        if i in (0, 4, 8, 10):
            dynamics = [(0, -3.4), (0.24, 0.6), (0.45, 1.9), (0.69, 2.2), (0.85, 0.25), (1, -3.4)]
        elif i in (3, 7, 9, 12):
            dynamics = [(0, -0.8), (0.23, 1.7), (0.44, 0.8), (0.67, 0.1), (0.89, -1.7), (1, -5.7)]
        elif i == 13:
            dynamics = [(0, -1.6), (0.28, 1.0), (0.52, -0.65), (0.71, -1.8), (0.91, -6.0), (1, -22.0)]
        else:
            dynamics = [(0, -2.4), (0.29, 0.9), (0.44, 0.2), (0.68, 1.55), (0.88, -0.3), (1, -2.5)]
        phrases.append((i * 6, phrase.bow_dynamics(dynamics)))
    return place(phrases, length=LENGTH)


def build(take):
    if take not in ("duet", "previous", "dry", "dry_old", "cello", "cello_old", "violin", "violin_old", "surface"):
        raise ValueError("unknown NOTES_TIDE take")
    room = take in ("duet", "previous")
    old = take == "previous" or take.endswith("_old")
    high = Violin.concert(
        bow_texture=0.0 if old or take == "surface" else 1.0,
        attack=0.071,
        release=0.28,
        vibrato=0.112,
        vibrato_rate=5.52,
        vibrato_profile=(
            (0.0, 0.08, 0.88),
            (0.12, 0.79, 0.96),
            (0.41, 1.12, 1.0),
            (0.76, 0.97, 1.05),
            (1.0, 0.51, 0.94),
        ),
    )
    low = Cello.stopped(
        cello_model="classic" if old else "chamber",
        bow_texture=0.0 if old or take == "surface" else 1.0,
        attack=0.101,
        release=0.34,
        vibrato=0.083,
        vibrato_rate=4.73,
        vibrato_profile=(
            (0.0, 0.13, 0.91),
            (0.19, 0.75, 0.98),
            (0.44, 1.0, 1.02),
            (0.81, 0.94, 0.97),
            (1.0, 0.51, 0.89),
        ),
    )
    fx = (Room(size=0.62, decay=1.39, damp=0.55, mix=0.177),) if room else ()
    top = Track("violin", high, pan=-0.16 if room else 0.0, gain=-3.6, fx=fx)(line(True))
    bottom = Track("cello", low, pan=0.15 if room else 0.0, gain=-4.5, fx=fx)(line(False))
    music = bottom if take.startswith("cello") else top if take.startswith("violin") else bottom | top
    return Song(
        music,
        bpm=74,
        tempo=TEMPO,
        meter="3/4",
        key="C minor",
        title="Tide Lines",
        sample_rate=44100,
        seed=750,
        loudness=-21.8,
    )


song = build(os.environ.get("NOTES_TIDE", "duet"))
