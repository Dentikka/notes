"""Marina Steps. Syncopated dance for two nylon guitars, bass and kit."""

from __future__ import annotations

from fractions import Fraction

from notes import BassGuitar, ClassicalGuitar, Fader, Note, RockKit, Room, Song, Track, place, strum
from notes.engine.coil import OPEN
from notes.ir import GM_DRUMS

# Roots, then the upper chord grips, low to high. Leave the low register
# to the electric bass. The rhythm guitar plays short thumb-led strokes.
X = None
VOICES = {
    "dm": (38, (X, X, 0, 2, 1, 1)),  # Dm7
    "g": (31, (X, X, 0, 0, 0, 1)),  # G7
    "c": (36, (X, X, 2, 0, 0, 0)),  # Cmaj7
    "a": (33, (X, X, 2, 0, 2, 0)),  # A7
    "am": (33, (X, X, 2, 0, 1, 0)),  # Am7
    "bb": (34, (X, X, 3, 2, 3, 1)),  # Bbmaj7
    "f": (29, (X, X, 3, 2, 1, 0)),  # Fmaj7
    "e": (28, (X, X, 2, 1, 3, 0)),  # E7
    "d": (38, (X, X, 0, 2, 3, 1)),
}
CHART = ["dm", "g", "c", "a", "dm", "g", "c", "a", "bb", "f", "e", "am", "bb", "f", "g", "a", "dm", "g", "c", "a", "d"]
# Sixteenth positions. Long offbeats answer a short pickup figure.
HOOK = [(0, 65, 2), (3, 69, 4), (7, 67, 2), (10, 65, 3), (14, 64, 2)]
REPLY = [(0, 62, 3), (4, 59, 2), (6, 62, 2), (9, 65, 4), (14, 67, 2)]
MELODY = [
    HOOK,
    REPLY,
    [(0, 64, 5), (6, 62, 2), (9, 60, 3), (12, 59, 2), (14, 60, 2)],
    [(1, 61, 3), (5, 64, 2), (7, 67, 3), (12, 69, 3)],
    HOOK,
    [(0, 62, 3), (4, 59, 2), (6, 62, 2), (9, 67, 3), (12, 69, 2), (14, 71, 2)],
    [(0, 72, 5), (6, 71, 2), (9, 67, 3), (12, 64, 4)],
    [(0, 61, 6), (8, 57, 3)],
    # Sustained descending line, then a short answer at the octave.
    [(2, 74, 6), (9, 72, 2), (11, 70, 4)],
    [(1, 69, 4), (6, 67, 2), (9, 65, 5)],
    [(0, 64, 6), (7, 62, 3), (10, 59, 2), (13, 56, 3)],
    [(0, 57, 7), (9, 60, 2), (11, 64, 4)],
    [(0, 65, 3), (3, 70, 3), (7, 69, 2), (10, 67, 2), (12, 65, 2), (14, 62, 2)],
    [(0, 60, 4), (5, 64, 2), (7, 65, 4), (12, 69, 4)],
    [(0, 71, 3), (3, 74, 3), (7, 72, 2), (10, 71, 3), (14, 67, 2)],
    [(0, 64, 3), (4, 61, 3), (8, 57, 3)],
    HOOK,
    REPLY,
    [(0, 64, 3), (3, 67, 2), (5, 71, 2), (7, 72, 3), (10, 71, 2), (12, 67, 2), (14, 64, 2)],
    [(0, 61, 3), (3, 64, 2), (5, 67, 2), (7, 69, 3), (10, 67, 2), (12, 64, 2), (14, 61, 2)],
    [(0, 62, 6), (8, 57, 2), (11, 62, 5)],
]
LENGTH = 4 * len(CHART)
TEMPO = [
    (0, 108),
    (8, 111),
    (16, 114),
    (28, 108),
    (32, 103),
    (44, 107),
    (48, 112),
    (56, 115),
    (60, 110),
    (64, 114),
    (72, 117),
    (79, 111),
    (80, 96),
    (82, 88),
]


def at(i, tick):
    return 4 * i + Fraction(str(tick)) / 4


def theme():
    out = []
    for i, bar in enumerate(MELODY):
        for j, (t, p, w) in enumerate(bar):
            string = 1 if p >= 67 else 2 if p >= 60 else 3
            assert 0 <= p - OPEN[string - 1] <= 14
            touch = 0.79 if (j == 0 or t in (3, 9)) else 0.66
            if 8 <= i < 12:
                touch *= 0.88
            if i >= 16:
                touch *= 1.04
            params = dict(string=string)
            if w >= 4:
                params.update(vibrato=0.048, vibrato_rate=5.1, vibrato_delay=0.24)
            if (i, t) in ((1, 6), (5, 6), (11, 11), (12, 3), (17, 6), (18, 3), (19, 3)):
                params.update(legato=True, source_gain_db=2.1)
            if (i, t) in ((3, 5), (8, 2), (14, 3), (20, 0)):
                params.update(slide=-1.0, slide_time=0.062)
            out.append((at(i, t), Note(p, (w - 0.34) / 4, touch).param(**params)))
    return place(out, length=LENGTH)


def comp():
    shapes = []
    bass = []
    drums = []

    def hit(i, t, sound, v, **kw):
        drums.append((at(i, t), Note(GM_DRUMS[sound], 0.13, v).param(sound=sound, **kw)))

    for i, key in enumerate(CHART):
        root, grip = VOICES[key]
        if i == 20:
            for t, w in [(0, 0.75), (8, 0.25), (11, 1.08)]:
                shapes.append((at(i, t), strum(grip, w, vel=0.6, spread=0.059)))
                bass.append((at(i, t), Note(root, w, 0.69)))
                hit(i, t, "kick", 0.65)
            hit(i, 11, "tom_floor", 0.68)
            break
        sparse = i in (7, 15)
        soft = 8 <= i < 12
        if sparse:
            pattern = (0, 6, 8)
        elif soft:
            pattern = (0, 7, 12)
        else:
            pattern = (0, 6, 10, 14) if i % 2 == 0 else (3, 6, 11, 14)
        for j, t in enumerate(pattern):
            size = 0.69 if soft else 0.42 if t in (0, 6, 11) else 0.25
            hit_vel = 0.56 if j in (0, 2) else 0.48
            if i < 2 or soft:
                hit_vel *= 0.88
            stroke = strum(
                grip, size, vel=hit_vel, spread=0.052 if j % 2 == 0 else 0.031, direction="down" if j % 2 == 0 else "up"
            )
            shapes.append((at(i, t + 0.06), stroke))
        if i == 0:
            continue
        fifth = root + 7
        pulse = [(0, root, 5, 0.65), (6, fifth, 2, 0.52), (8, root, 4, 0.63)]
        if not sparse:
            pulse.append((14, fifth, 1.5, 0.51))
        if i in (7, 15):
            following = VOICES[CHART[i + 1]][0]
            pulse[-1] = (8, root, 2, 0.64)
            pulse.extend([(11, following - 2, 1.5, 0.6), (13, following - 1, 2.4, 0.65)])
        for t, p, w, v in pulse:
            bass.append((at(i, t), Note(p, w / 4, v).param(technique="finger" if w > 2 else "mute")))
        if i == 1:
            hit(i, 12, "rim", 0.34)
            hit(i, 14, "rim", 0.43)
            continue
        for t in (0, 8) if sparse or soft else (0, 6, 8, 14):
            hit(i, t, "kick", 0.65 if t % 8 == 0 else 0.44)
        for t in (4,) if sparse else (4, 12):
            hit(i, t + 0.05, "rim", 0.55 if not soft else 0.44)
        for t in range(0, 10 if sparse else 16, 2):
            hit(i, t, "hat", 0.32 if t % 4 == 0 else 0.24, hat_openness=0.12 if t != 14 else 0.36)
        if sparse:
            for t, drum in ((11, "tom_hi"), (13, "tom_mid"), (15, "tom_lo")):
                hit(i, t, drum, 0.52 + 0.03 * (t - 11))
    return place(shapes, length=LENGTH), place(bass, length=LENGTH), place(drums, length=LENGTH)


def build():
    assert len(MELODY) == len(CHART)
    guitar, bass, drums = comp()
    room = Room(size=0.47, decay=0.72, damp=0.59, mix=0.125)
    rise = Fader(
        points=[
            (0, -1.7),
            (6, 0.0),
            (18, 1.0),
            (27, 0.5),
            (31, -1.0),
            (32, -1.8),
            (43, -0.2),
            (51, 0.6),
            (59, 1.25),
            (63, -2.0),
            (64, 0.5),
            (74, 1.0),
            (79, 1.65),
            (82, 0.0),
            (84, -3.0),
        ]
    )
    high = ClassicalGuitar.soft_pick(width=0.91, sympathetic=0.38)
    low = ClassicalGuitar(register_balance=0.52, pick_hardness=0.36, width=0.63)
    kit = RockKit(
        shell_model="studio",
        shell_overheads=0.49,
        shell_ambience=0.15,
        hat_model="plates",
        hat_color=0.24,
        resonant_snare=True,
        wire_brightness=0.32,
    )
    music = Track("lead", high, pan=0.1, gain=10.0, fx=(rise, room))(theme())
    music = music | Track("rhythm", low, pan=-0.3, gain=1.0, fx=(rise, room))(guitar)
    music = music | Track("bass", BassGuitar.articulated(tone=0.43), gain=-5.0, fx=(rise,))(bass)
    music = music | Track("kit", kit, gain=-2.2, fx=(rise,))(drums)
    return Song(
        music, bpm=108, tempo=TEMPO, key="D minor", sample_rate=44100, seed=423, loudness=-21.8, title="Marina Steps"
    )


song = build()
