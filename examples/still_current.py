"""Still Current. A held electric melody over a moving piano part in E minor."""

import os
from fractions import Fraction as Q

from notes import Cabinet, Delay, Fader, Filter, Note, Piano, Room, SingleCoilGuitar, Song, Track, TwoStageDrive, place

# Quarter-note clock. String numbers start at high E.
LINES = [
    [(59, 2, 8)],
    [(55, 3, 3), (57, 3, 1), (59, 2, 2), (64, 1, 2)],
    [(62, 2, 6), (59, 2, 1), (55, 3, 1)],
    [(57, 3, 3), (54, 4, 3), (52, 4, 1), (54, 4, 1)],
    [(55, 3, 2), (59, 2, 2), (64, 2, 4)],
    [(67, 1, 5), (64, 2, 1), (62, 2, 1), (59, 2, 1)],
    [(60, 2, 3), (64, 2, 1), (67, 1, 2), (69, 1, 2)],
    [(71, 1, 6), (69, 1, 1), (67, 1, 1)],
    [(66, 1, 1), (67, 1, 1), (71, 1, 2), (76, 1, 4)],
    [(74, 1, 3), (71, 1, 1), (67, 1, 2), (64, 2, 2)],
    [(62, 2, 4), (59, 2, 2), (57, 3, 1), (55, 3, 1)],
    [(54, 4, 3), (51, 4, 3), (47, 5, 2)],
    [(59, 2, 8)],
    [(55, 3, 3), (57, 3, 1), (59, 2, 2), (52, 4, 2)],
    [(54, 4, 4), (51, 4, 3), (47, 5, 1)],
    [(40, 6, 8)],
]
VOICES = [
    (40, 47, 55, 62),
    (36, 48, 55, 64),
    (31, 50, 59, 62),
    (38, 45, 54, 62),
    (40, 47, 55, 59),
    (36, 43, 52, 60),
    (33, 48, 52, 60),
    (35, 47, 54, 63),
    (40, 47, 55, 64),
    (36, 48, 55, 64),
    (31, 50, 55, 59),
    (35, 47, 54, 63),
    (40, 47, 55, 62),
    (36, 43, 52, 60),
    (35, 47, 54, 63),
    (40, 47, 55, 64),
]
END = 64


def lead():
    events = []
    for bar, notes in enumerate(LINES):
        t = 0
        for key, string, count in notes:
            length = Q(count, 2)
            v = 0.81 if t == 0 else 0.76 if count >= 2 else 0.62
            if bar in (0, 12, 15):
                v = 0.735
            params = dict(string=string, pick_hardness=0.48)
            if count >= 3 and key > 45:
                params.update(vibrato=0.093, vibrato_rate=5.13, vibrato_delay=0.44)
            if (bar, t) in [(1, 6), (7, 0), (8, 4), (12, 0)]:
                params.update(slide=-2.0, slide_time=0.115)
            elif (bar, t) in [(1, 3), (6, 3), (8, 1), (9, 3)] and notes[0][1] == string:
                params.update(legato=True)
            events.append((bar * 4 + Q(t, 2), Note(key, length - Q(1, 48), v).param(**params)))
            t += count
        assert t == 8
    guitar = SingleCoilGuitar.dual_pick(
        amplified=False,
        pick_softness=1.0,
        pick_focus=1.0,
        length_loss=float(os.getenv("NOTES_CURRENT_LOSS", "1")),
        wire_dispersion=float(os.getenv("NOTES_CURRENT_DISPERSION", "0")),
        linked_stops=True,
        sympathetic_model="extended",
        sympathetic=0.82,
    )
    fx = (
        TwoStageDrive.rodent(input_db=-39.0),
        Cabinet(model="stack_mic", tone=0.21, room=0.0),
        Filter(cutoff=4100.0),
        Filter(kind="peak", cutoff=2300.0, gain_db=-6.0, q=0.95),
        Fader(
            points=[
                (0, -0.8),
                (15, 0.3),
                (26, 0.86),
                (32, 1.25),
                (39, 0.38),
                (47, -1.2),
                (55, -0.35),
                (60, 0.65),
                (63.98, -1.4),
            ]
        ),
        Delay(time=0.75, mix=0.071, feedback=0.18, tone=2300.0),
        Room(size=0.65, decay=1.48, mix=0.17),
    )
    return Track("electric", guitar, pan=-0.08, gain=4.0, fx=fx)(place(events, length=END))


def keys():
    events = []
    pedal = []
    for i, voicing in enumerate(VOICES):
        level = [0.41, 0.46, 0.48, 0.42, 0.49, 0.5, 0.56, 0.58, 0.63, 0.54, 0.49, 0.43, 0.39, 0.45, 0.4, 0.36][i]
        pattern = [(0, 0, 2.4), (0.52, 1, 1.15), (1, 2, 0.81), (1.54, 3, 1.08), (2.5, 2, 0.69), (3, 1, 0.65)]
        if i in (0, 12):
            pattern = [(1.52, 0, 2.1), (2, 1, 1.5), (2.54, 2, 0.87), (3.04, 3, 0.75)]
        elif i in (3, 7, 11, 14):
            pattern = [(0, 0, 1.92), (0.49, 1, 1.38), (1, 2, 0.88), (1.02, 3, 0.86), (2.51, 1, 0.7), (2.54, 2, 0.76)]
        elif i == 15:
            pattern = [(0.035 * j, j, 3.8 - 0.035 * j) for j in range(4)]
        for t, k, n in pattern:
            events.append((4 * i + t, Note(voicing[k], n, level * (1.07, 0.83, 0.97, 0.9)[k])))
        pedal.extend([(4 * i + (0.0 if i == 15 else 0.12), 0.76), (4 * i + 3.82, 0.0)])
    piano = Piano.grand(
        register_model="balanced",
        damper_model="graded",
        key_return=1.0,
        restrike=1.0,
        repetition_damping=1.0,
        hammer_reset=0.5,
        unison_motion=1.0,
        stretch_tuning=1.0,
    )
    return Track("piano", piano, gain=11.0, pan=0.19, sustain_pedal=pedal, fx=(Room(size=0.65, decay=1.48, mix=0.18),))(
        place(events, length=END)
    )


song = Song(
    lead() | keys(),
    title="Still Current",
    bpm=78,
    key="E minor",
    seed=451,
    sample_rate=44100,
    loudness=-21.8,
    tempo=[
        (0, 73),
        (4, 78),
        (12, 76),
        (16, 81),
        (24, 84),
        (32, 86),
        (40, 80),
        (44, 76),
        (47, 69),
        (48, 74),
        (52, 78),
        (56, 73),
        (60, 66),
    ],
)
