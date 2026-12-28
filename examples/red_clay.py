"""Red Clay. Solo cello in a slow six, with rests between the bow gestures."""

import os
from fractions import Fraction as Q

from notes import Cello, Note, Room, Song, Track, cat, place

# Durations in sixteenths. A plus sign marks a bow change inside the slur.
LINES = [
    (0, "ring", 0.69, "45/5 52/3 55/2 53/2 +52/7"),
    (2, "lift", 0.62, "48/4 50/2 52/3 50/1 48/2 +47/7"),
    (4, "stop", 0.64, "45/3 48/2 52/1 57/4"),
    (5, "stop", 0.71, "55/3 53/2 52/1 50/4"),
    (6, "ring", 0.73, "53/5 57/1 60/4 59/2 +57/8"),
    (8, "lift", 0.62, "55/2 59/3 62/1 64/4 62/2 +60/4 59/2 55/3"),
    (10, "ring", 0.78, "57/4 60/2 64/6 +65/4 64/2 60/4"),
    (12, "stop", 0.6, "59/3 55/1 52/2 50/4"),
    (13, "lift", 0.57, "48/3 47/1 45/2 44/4"),
    (14, "ring", 0.64, "45/5 52/3 55/2 53/2 +52/6 48/2 47/2"),
    (16, "ring", 0.58, "45/14"),
]


def build(setting):
    if setting not in ("classic", "long", "phrased", "texture", "arco"):
        raise ValueError(setting)
    music = []
    for i, (bar, finish, level, line) in enumerate(LINES):
        notes = []
        for code in line.split():
            k, n = map(int, code.split("/"))
            item = Note(k, Q(n, 4), level * (0.83 if n <= 2 else 1.0))
            if code.startswith("+"):
                item = item.rebow(f"arc-{i}", brake=0.060, recovery=0.083, residual_db=-14.0)
            notes.append(item)
        phrase = cat(notes)
        if len(notes) > 1:
            phrase = phrase.slur(f"arc-{i}", transition=0.024, dip_db=2.6, dip_time=0.069)
        phrase = phrase.bow_dynamics([(0.0, -1.6), (0.27, 0.65), (0.56, 1.8), (0.82, -0.35), (1.0, -2.2)])
        if setting in ("phrased", "texture", "arco"):
            phrase = phrase.param(bow_end=finish)
        music.append((3 * bar, phrase))
    factory = Cello.arco if setting in ("texture", "arco") else Cello.stopped
    cello = factory(
        bow_detail=float(setting == "arco"),
        vibrato=0.093,
        pressure=0.49,
        bow_noise=0.016,
        bow_noise_lowpass=4200.0,
        bow_onset=1.0,
        release=0.82 if setting == "long" else 0.18,
        bow_release=float(setting == "long"),
    )
    part = Track("cello", cello, fx=(Room(decay=0.98, mix=0.095, damp=0.58),))(place(music, length=54))
    return Song(
        part,
        title="Red Clay",
        meter="6/8",
        key="A minor",
        seed=487,
        sample_rate=44100,
        bpm=74,
        tempo=[
            (0, 74),
            (6, 77),
            (12, 86),
            (18, 80),
            (24, 88),
            (30, 84),
            (34, 77),
            (36, 82),
            (42, 71),
            (47, 62),
            (48, 57),
        ],
        loudness=-22.0,
    )


song = build(os.environ.get("NOTES_CLAY", "phrased"))
