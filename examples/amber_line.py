"""Amber Line. A long ascent on the G string, answered on D and A."""

import os
from fractions import Fraction as Q

from notes import Cello, Note, Room, Song, Track, cat, place

# Start beat, intensity, release and phrasing. Time units are eighth notes.
PHRASES = [
    (0, 0.48, "lift", "G43:3 G50:2 G53:1 G55:2 +G57:4 G58:1 G57:2"),
    (8, 0.57, "stop", "G55:2 G53:1 G50:3 G48:2 +G50:5"),
    (15, 0.55, "lift", "G53:2 G55:3 G57:1 G58:2 +G60:3 G62:3"),
    (22, 0.71, "lift", "D62:2 D65:3 D64:1 +A67:4 A69:2 A70:3"),
    (30, 0.58, "stop", "A69:1 A67:1 D65:3 D62:2 +D60:2 D58:3 D57:2"),
    (38, 0.44, "ring", "G55:3 G53:1 G50:2 +G48:2 G50:2 G43:8"),
]


def build(amount, *, relative=False):
    phrases = []
    for start, velocity, end, words in PHRASES:
        seq = []
        for word in words.split():
            code, duration = word.lstrip("+").split(":")
            vel = velocity * (0.81 if duration == "1" else 1.0)
            item = Note(int(code[1:]), Q(int(duration), 2), vel).param(cello_string=code[0])
            if word.startswith("+"):
                item = item.rebow(brake=0.069, recovery=0.092, residual_db=-14.0)
            seq.append(item)
        line = cat(seq).slur(f"line-{start}", transition=0.034, dip_db=2.3, dip_time=0.065)
        line = line.bow_dynamics([(0.0, -2.0), (0.32, 0.68), (0.68, 1.55), (0.86, 0.03), (1.0, -3.1)])
        phrases.append((start, line.param(bow_end=end)))
    player = Cello.stopped(
        position_colour=amount,
        relative_strings=relative,
        register_balance=2.0 / 3,
        bow_onset=1.0,
        release=0.18,
        vibrato=0.09,
        pressure=0.49,
        bow_noise=0.016,
        bow_noise_lowpass=4200.0,
    )
    music = Track("cello", player, fx=(Room(decay=1.13, mix=0.12, damp=0.58),))(place(phrases, length=48))
    return Song(
        music,
        title="Amber Line",
        key="G minor",
        bpm=87,
        sample_rate=44100,
        seed=305,
        loudness=-22.0,
        tempo=[(0, 83), (8, 86), (13, 79), (15, 88), (22, 93), (28, 85), (30, 90), (37, 76), (42, 71), (46, 63)],
    )


song = build(float(os.environ.get("NOTES_AMBER_POSITION", "1")), relative=os.environ.get("NOTES_AMBER_RELATIVE") == "1")
