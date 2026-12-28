"""Silver Thread. A nocturne in A flat with accelerating trills."""

import os
from fractions import Fraction as Q

from notes import Note, Piano, Room, Song, Track, place, trill

# Half-beat units. Each turn takes the exact time of the notes it replaces.
CHART = "AefD" + "bEAA" + "fcDb" + "fDbE" + "AefD" + "bEAA"
LEFT = {
    "A": (44, 51, 60),
    "e": (43, 51, 58),
    "f": (41, 48, 56),
    "D": (37, 44, 53),
    "b": (34, 41, 49),
    "E": (39, 46, 55),
    "c": (36, 43, 51),
}
THEME = [
    "72/3 70/1 68/2",
    "67/2 70/2 75/2",
    "77/3 75/1 72/2",
    "73/4 68/2",
    "70/2 73/2 77/2",
    "75/2 70/1 68/1 67/2",
    "68/4 72/2",
    "70/2 68/4",
]
MIDDLE = [
    "65/2 68/2 72/2",
    "75/4 72/2",
    "73/2 72/1 70/1 68/2",
    "65/3 61/1 58/2",
    "60/2 65/2 68/2",
    "73/3 72/1 68/2",
    "70/2 73/2 77/2",
    "79/4 75/2",
]
HOME = [
    THEME[0],
    THEME[1],
    "77/2 80/2 84/2",
    "85/3 84/1 80/2",
    "77/2 73/2 70/2",
    "75/2 73/1 70/1 67/2",
    "68/3 63/1 60/2",
    "68/6",
]
# Bar and start tick -> neighbour, pairs, final/initial rate, first and last force.
TURNS = {
    (1, 4): (77, 5, 1.9, 0.26, 0.4),
    (3, 0): (75, 9, 2.1, 0.38, 0.225),
    (5, 0): (77, 5, 1.6, 0.33, 0.23),
    (7, 2): (70, 10, 2.7, 0.26, 0.44),
    (9, 0): (77, 10, 2.4, 0.36, 0.225),
    (11, 0): (67, 7, 1.75, 0.26, 0.39),
    (13, 0): (75, 8, 2.0, 0.29, 0.47),
    (15, 0): (80, 11, 2.6, 0.32, 0.54),
    (18, 4): (85, 5, 1.7, 0.30, 0.48),
    (20, 0): (79, 6, 2.0, 0.41, 0.26),
    (22, 0): (70, 8, 1.85, 0.32, 0.21),
}


def music():
    notes = []
    for bar, (chord, phrase) in enumerate(zip(CHART, THEME + MIDDLE + HOME, strict=True)):
        start = 3 * bar
        base, fifth, top = LEFT[chord]
        arc = 0.87 if bar < 4 else 1.05 if 12 <= bar < 20 else 0.86 if bar >= 21 else 0.96
        if bar == 23:
            for j, k in enumerate((32, 39, 44, 51, 60, 63)):
                notes.append((start + Q(j, 19), Note(k, Q(11, 4) - Q(j, 19), 0.38 - j * 0.014)))
        else:
            notes.append((start, Note(base, Q(9, 4), 0.40 * arc)))
            notes.append((start + Q(1, 2), Note(fifth, Q(31, 20), 0.33 * arc)))
            if bar not in (7, 9, 15, 22):
                notes.append((start + 1, Note(top, Q(7, 4), 0.32 * arc)))
            if bar in (0, 2, 4, 8, 10, 12, 16, 18, 20):
                notes.append((start + Q(9, 4), Note(fifth, Q(1, 2), 0.29 * arc)))
        tick = 0
        for word in phrase.split():
            key, n = map(int, word.split("/"))
            width = Q(n, 2)
            if (bar, tick) in TURNS:
                upper, count, ratio, v0, v1 = TURNS[bar, tick]
                tone = trill(key, upper, width, pairs=count, rate_ratio=ratio, vel=v0, end_vel=v1, gate=0.98)
            else:
                strength = 0.65 if tick == 0 else 0.5 if n == 1 else 0.59
                tone = Note(key, width * Q(24, 25), strength * arc)
            notes.append((start + Q(tick, 2), tone))
            tick += n
        assert tick == 6
    return place(notes, length=72)


piano = Piano.grand(
    register_model="balanced",
    damper_model="graded",
    key_return=1.0,
    restrike=1.0,
    repetition_damping=1.0,
    hammer_reset=float(os.getenv("NOTES_THREAD", ".5")),
    stretch_tuning=float(os.getenv("NOTES_THREAD_STRETCH", "0")),
)
song = Song(
    Track("piano", piano, fx=(Room(decay=1.03, damp=0.58, mix=0.13),))(music()),
    title="Silver Thread",
    key="Ab major",
    meter="6/8",
    bpm=87,
    sample_rate=44100,
    seed=961,
    tempo=[
        (0, 87),
        (6, 91),
        (12, 94),
        (21, 84),
        (24, 92),
        (36, 99),
        (45, 93),
        (48, 101),
        (54, 106),
        (60, 96),
        (66, 85),
        (69, 66),
    ],
    loudness=-23.0,
)
