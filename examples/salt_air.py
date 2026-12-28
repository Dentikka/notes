"""Salt Air. Violin and steel strings in D major, with a quiet low-string pickup."""

import os
from fractions import Fraction as Q

from notes import Note, Room, Song, SteelGuitar, Track, Violin, cat, place

# Start beat, velocity and note lengths in eighths.
BOWS = [
    (0, 0.43, "G57/3 G59/1 G62/3"),
    (4, 0.48, "D66/3 D64/1 D62/2 G59/2"),
    (8, 0.58, "G59/1 G62/2 G64/1 +D66/3"),
    (12, 0.51, "D64/2 D62/2 G61/3"),
    (16, 0.62, "D62/3 D64/1 D66/4 +A69/3 A71/1 A74/3"),
    (24, 0.67, "A76/2 A74/1 A71/2 A69/2"),
    (28, 0.64, "A73/3 A71/1 A69/3"),
    (32, 0.79, "E78/3 E76/1 A74/4 +A71/2 A69/1 D66/2 D64/2"),
    (40, 0.53, "D62/3 G59/1 G57/3"),
    (44, 0.42, "G55/2 G57/2 G62/4"),
]
CHORDS = {
    "D": ((4, 50), (3, 57), (2, 62), (1, 66)),
    "G": ((6, 43), (4, 50), (3, 55), (2, 59)),
    "A": ((5, 45), (4, 52), (3, 57), (2, 61)),
    "Bm": ((5, 47), (4, 54), (3, 59), (2, 62)),
    "Em": ((6, 40), (4, 52), (3, 55), (2, 59)),
}
END = 48


def violin():
    phrases = []
    for start, velocity, words in BOWS:
        notes = []
        for token in words.split():
            code, width = token.lstrip("+").split("/")
            length = int(width)
            note = Note(int(code[1:]), Q(length, 2), velocity * (0.82 if length == 1 else 1.0)).param(
                violin_string=code[0]
            )
            if token.startswith("+"):
                note = note.rebow(brake=0.06, recovery=0.076, residual_db=-12.0)
            notes.append(note)
        line = cat(notes).slur(f"tide-{start}", transition=0.023, dip_db=2.2, dip_time=0.058)
        line = line.bow_dynamics([(0.0, -1.0), (0.38, 1.0), (0.64, 0.65), (1.0, -3.0 if start < 44 else -6.0)])
        phrases.append((start, line))
    source = Violin.concert(
        bow_capture=float(os.getenv("NOTES_SALT_CAPTURE", "1")),
        vibrato=0.093,
        vibrato_rate=5.44,
        attack=0.096,
        release=0.36,
        vibrato_profile=((0.0, 0.16, 0.94), (0.25, 0.91, 1.0), (0.67, 1.08, 1.02), (1.0, 0.51, 0.94)),
    )
    return Track("violin", source, pan=0.1, gain=-5.4, fx=(Room(decay=1.28, mix=0.14),))(place(phrases, length=END))


def steel():
    events = []
    for bar, chord in enumerate(["-", "D", "G", "A", "Bm", "G", "Em", "A", "D", "G", "A", "D"]):
        if not bar:
            continue
        steps = [(0, 0), (1, 1), (2, 2), (3, 3), (5, 2), (6, 1)]
        if bar in (3, 7, 10):
            steps = [(0, 0), (1, 1), (3, 2), (4, 3), (6, 1), (7, 2)]
        if bar == 11:
            steps = [(0, 0), (1, 1), (4, 2), (4.13, 3)]
        for tick, index in steps:
            wire, key = CHORDS[chord][index]
            gate = min(3.9 - 0.5 * tick, 2.8 if bar == 11 else 1.64)
            loud = (0.68, 0.48, 0.56, 0.59)[index] * (0.85 if bar in (1, 10, 11) else 1.0)
            n = Note(key, gate, loud).param(string=wire, pick_hardness=0.38)
            events.append((bar * 4 + tick * 0.5, n))
    return Track(
        "steel",
        SteelGuitar(attack="prepared", sympathetic=0.54),
        gain=-2.0,
        pan=-0.21,
        fx=(Room(decay=1.02, mix=0.12),),
    )(place(events, length=END))


song = Song(
    violin() | steel(),
    title="Salt Air",
    key="D major",
    bpm=99,
    seed=217,
    sample_rate=44100,
    loudness=-21.8,
    tempo=[(0, 90), (4, 98), (12, 96), (16, 103), (24, 107), (32, 103), (39, 96), (44, 82), (46, 73)],
)
