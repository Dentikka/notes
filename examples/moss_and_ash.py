"""Moss and Ash. A cello and a violin exchange a single four-bar line."""

import os

from notes import Cello, Note, Room, Song, Track, Violin, cat, place

# Starts in beats, lengths in eighths. The upper voice enters after the solo.
LOW = [
    (0, 0.57, "50/5 53/1 57/3 55/1 53/2"),
    (6, 0.52, "52/4 48/2 50/5"),
    (12, 0.46, "46/6 45/4"),
    (18, 0.43, "43/3 46/3 45/5"),
    (24, 0.60, "50/4 53/2 57/4 60/2"),
    (30, 0.64, "58/4 57/1 55/1 53/5"),
    (36, 0.53, "52/4 55/2 57/4 52/2"),
    (42, 0.45, "50/6 38/5"),
]
HIGH = [
    (12, 0.46, "74/5 77/1 81/3 79/1 77/2"),
    (18, 0.55, "76/4 72/2 73/5"),
    (24, 0.62, "74/4 72/2 69/3 72/2"),
    (30, 0.68, "79/3 77/1 76/2 77/3 81/2"),
    (36, 0.56, "79/4 76/2 73/3 69/2"),
    (42, 0.42, "74/5 77/1 74/5"),
]


def line(rows, low):
    out = []
    for start, v, words in rows:
        notes = []
        steps = 0
        for word in words.split():
            key, n = map(int, word.split("/"))
            note = Note(key, n / 2, v * (0.83 if n == 1 else 1.0))
            if steps == 6:
                note = note.rebow(brake=0.06, recovery=0.084, residual_db=-12.0)
            notes.append(note)
            steps += n
        phrase = cat(notes).slur(f"duo-{start}", transition=0.035, dip_db=2.0, dip_time=0.076)
        phrase = phrase.bow_dynamics([(0.0, -1.6), (0.2, 0.25), (0.55, 1.9), (0.79, 0.12), (1.0, -3.1)])
        if low:
            phrase = phrase.param(bow_end="ring" if start == 42 else "lift")
        out.append((start, phrase))
    return place(out, length=48)


def build(wander, colour=0., fluctuation=0., drift=0., swell=0., pressure=0.):
    room = Room(decay=1.27, size=0.56, damp=0.56, mix=0.11)
    profile = ((0.0, 0.04, 0.92), (0.21, 0.91, 0.98), (0.6, 1.13, 1.02), (0.88, 0.90, 1.0), (1.0, 0.51, 0.94))
    c = Cello.arco(
        vibrato=0.115,
        vibrato_rate=5.1,
        vibrato_colour=colour,
        bow_fluctuation=fluctuation,
        finger_drift=drift,
        bow_swell=swell,
        vibrato_profile=profile,
        vibrato_wander=wander,
        cello_string="auto",
        relative_strings=True,
        position_colour=1.0,
        register_balance=0.66,
        release=0.18,
    )
    v = Violin.concert(
        bow_texture=0.83,
        bow_capture=1.0,
        soft_entry=1.0,
        pressure_rise=pressure,
        vibrato=0.141,
        vibrato_rate=5.47,
        vibrato_colour=colour,
        bow_fluctuation=fluctuation,
        finger_drift=drift,
        bow_swell=swell,
        vibrato_profile=profile,
        vibrato_wander=wander,
        release=0.4,
    )
    part = Track("cello", c, pan=0.19, fx=(room,))(line(LOW, True))
    part |= Track("violin", v, pan=-0.2, gain=-1.05, fx=(room,))(line(HIGH, False))
    return Song(
        part,
        title="Moss and Ash",
        key="D minor",
        meter="3/4",
        sample_rate=44100,
        bpm=81,
        seed=605,
        tempo=[(0, 77), (6, 73), (12, 79), (18, 77), (24, 85), (30, 87), (36, 78), (42, 71), (45, 60)],
        loudness=-22.0,
    )


song = build(float(os.getenv("NOTES_MOSS", "1")), float(os.getenv("NOTES_MOSS_COLOUR", "0")),
             float(os.getenv("NOTES_MOSS_FLUCTUATION", "0")), float(os.getenv("NOTES_MOSS_DRIFT", "0")),
             float(os.getenv("NOTES_MOSS_SWELL", "0")), float(os.getenv("NOTES_MOSS_PRESSURE", "0")))
