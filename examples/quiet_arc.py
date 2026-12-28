"""Quiet Arc. A piano question in D minor, answered by a solo cello."""

import os
from fractions import Fraction as Q

from notes import Cello, Fader, Note, Piano, Room, Song, Track, cat, place

# Bass, inner fifth or sixth, then the melody in eighths.
CHART = [
    (38, 57, [(69, 2), (72, 1), (74, 3)]),
    (34, 53, [(77, 2), (76, 1), (74, 2), (72, 1)]),
    (41, 57, [(69, 3), (67, 1), (65, 2)]),
    (36, 55, [(64, 4), (67, 2)]),
    (38, 53, [(69, 3), (72, 1), (74, 2)]),
    (34, 53, [(77, 4), (74, 2)]),
    (31, 55, [(79, 2), (77, 2), (74, 2)]),
    (33, 57, [(76, 4), (73, 2)]),
    (38, 57, [(81, 2), (79, 1), (77, 3)]),
    (34, 53, [(74, 3), (72, 1), (69, 2)]),
    (33, 52, [(67, 2), (64, 1), (61, 3)]),
    (38, 53, [(62, 6)]),
]
DYNAMICS = (0.29, 0.33, 0.32, 0.26, 0.4, 0.46, 0.55, 0.64, 0.79, 0.53, 0.36, 0.25)


def piano():
    part = []
    pedal = []
    for i, (bass, inner, melody) in enumerate(CHART):
        v = DYNAMICS[i]
        t = 3 * i
        part.append((t + Q(1, 48), Note(bass, 2.32, v * 0.81)))
        part.append((t + Q(15, 32), Note(inner, 1.76, v * 0.72)))
        if i in (4, 5, 6, 7, 8, 9):
            part.append((t + Q(63, 32), Note(62 if i in (4, 6) else inner + 12, 0.77, v * 0.64)))
        tick = 0
        for key, n in melody:
            vel = v * (1.0 if tick == 0 else 0.8 if n == 1 else 0.91)
            part.append((t + Q(tick, 2), Note(key, Q(n, 2) - Q(1, 32), vel)))
            tick += n
        assert tick == 6
        pedal.extend([(t + 0.055, 0.73), (t + 2.86, 0.0)])
    inst = Piano.grand(
        register_model="balanced",
        stretch_tuning=1.0,
        unison_motion=1.0,
        damper_model="graded",
        touch_voicing=float(os.environ.get("NOTES_ARC_TOUCH", "1")),
        key_return=1.0,
        restrike=1.0,
        repetition_damping=1.0,
        hammer_reset=0.5,
    )
    contour = Fader(points=[(0, 3.2), (9, 2.8), (12, 0.0), (23, 0.0), (25, -0.9), (30, 0.5), (35.9, 2.0)])
    return Track(
        "piano", inst, gain=11.0, pan=0.12, sustain_pedal=pedal, fx=(contour, Room(size=0.54, decay=1.3, mix=0.135))
    )(place(part, length=36))


def cello():
    phrases = []
    for bar, v, line, end in [
        (4, 0.5, [(50, 3), (53, 1), (57, 2), (58, 4), (57, 2)], "lift"),
        (6, 0.59, [(55, 2), (53, 2), (50, 2), (52, 3), (49, 2)], "stop"),
        (8, 0.66, [(50, 4), (53, 2), (58, 3), (57, 1), (53, 2)], "lift"),
        (10, 0.43, [(52, 3), (49, 3), (50, 5)], "ring"),
    ]:
        notes = []
        tick = 0
        for key, n in line:
            note = Note(key, Q(n, 2), v * (0.85 if n == 1 else 1.0))
            if tick == 6:
                note = note.rebow(brake=0.06, recovery=0.095, residual_db=-14.0)
            notes.append(note)
            tick += n
        phrase = cat(notes).slur(f"arc-{bar}", transition=0.026, dip_db=2.4, dip_time=0.07)
        phrase = phrase.bow_dynamics([(0.0, -2.0), (0.37, 1.2), (0.68, 0.4), (1.0, -4.0)]).param(bow_end=end)
        phrases.append((3 * bar, phrase))
    inst = Cello.stopped(
        vibrato=0.087, pressure=0.49, bow_noise=0.016, bow_noise_lowpass=4200.0, bow_onset=1.0, release=0.18,
        register_balance=float(os.environ.get("NOTES_ARC_BALANCE", "0")),
    )
    contour = Fader(
        points=[(0, 0.0), (14, 0.0), (16, -2.0), (18, 0.0), (25, 0.0), (27, -3.0), (29, -2.0), (30, 0.6), (35.9, 0.0)]
    )
    return Track("cello", inst, gain=-17.4, pan=-0.12, fx=(contour, Room(size=0.54, decay=1.3, mix=0.14)))(
        place(phrases, length=36)
    )


song = Song(
    piano() | cello(),
    title="Quiet Arc",
    bpm=72,
    meter="3/4",
    key="D minor",
    sample_rate=44100,
    seed=529,
    tempo=[(0, 68), (3, 72), (9, 64), (12, 74), (18, 77), (24, 75), (27, 71), (30, 63), (33, 54)],
    loudness=-22.0,
)
