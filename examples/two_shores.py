"""Two Shores. A short solo cello air with the theme played on two strings."""

import os
from fractions import Fraction as Q

from notes import Cello, Note, Room, Song, Track, cat, place

# Same written pitches in both statements. The second answer climbs onto A.
THEME = "D57/3 D60/1 D62/2 +D65/3 D64/1 D62/2"
LINES = [
    (0, 0.54, "lift", THEME),
    (2, 0.47, "stop", "D60/2 D57/2 D53/2 +G50/3 G48/2"),
    (4, 0.58, "lift", THEME.replace("D", "A")),
    (6, 0.65, "lift", "A67/3 A65/1 A64/2 +A69/3 A67/2 A65/1"),
    (8, 0.57, "stop", "A64/2 A62/3 A60/1 +D60/3 D57/2"),
    (10, 0.45, "ring", "D53/3 D52/1 D50/2 +G45/2 C38/4"),
]


def build(version):
    if version not in ("neutral", "written", "auto"):
        raise ValueError("NOTES_SHORES must be neutral, written or auto")
    phrases = []
    for bar, vel, ending, line in LINES:
        notes = []
        for token in line.split():
            code, length = token.lstrip("+").split("/")
            count = int(length)
            note = Note(int(code[1:]), Q(count, 2), vel * (0.84 if count == 1 else 1.0))
            if version == "written":
                note = note.param(cello_string=code[0])
            if token.startswith("+"):
                note = note.rebow(brake=0.06, recovery=0.079, residual_db=-13.0)
            notes.append(note)
        phrase = cat(notes).slur(f"shore-{bar}", transition=0.026, dip_db=2.2, dip_time=0.067)
        phrase = phrase.bow_dynamics([(0.0, -1.6), (0.27, 0.65), (0.62, 1.3), (0.88, -0.25), (1.0, -2.2)])
        phrases.append((3 * bar, phrase.param(bow_end=ending)))
    cello = Cello.stopped(
        vibrato=0.093,
        pressure=0.49,
        bow_noise=0.016,
        bow_noise_lowpass=4200.0,
        register_balance=2.0 / 3,
        bow_onset=1.0,
        release=0.18,
        cello_string="auto" if version == "auto" else "neutral",
    )
    track = Track("cello", cello, fx=(Room(decay=1.14, mix=0.125, damp=0.59),))
    return Song(
        track(place(phrases, length=36)),
        title="Two Shores",
        bpm=79,
        meter="6/8",
        key="D minor",
        sample_rate=44100,
        seed=827,
        loudness=-22.0,
        tempo=[(0, 77), (6, 82), (11, 70), (12, 77), (18, 84), (24, 80), (29, 74), (30, 70), (33, 60)],
    )


song = build(os.environ.get("NOTES_SHORES", "written"))
