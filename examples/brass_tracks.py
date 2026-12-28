"""Brass Tracks. Four-bar drum call, syncopated bass answer and a floor-tom break."""

import os
from fractions import Fraction as Q

from notes import BassGuitar, Note, RockKit, Song, Track, hit, place

END = 64
# Sixteenth positions in a bar. A dot of swing on the weak sixteenths.
PULSES = [
    (0, 6, 10),
    (0, 3, 7, 10, 14),
    (0, 6, 10, 13),
    (0, 3, 6, 11),
    (0, 6, 10),
    (0, 3, 7, 10, 14),
    (0, 6, 10, 13),
    (0, 3, 6, 11),
    (0, 3, 6, 10, 14),
    (0, 6, 9, 11),
    (0, 3, 6, 10, 14),
    (0, 6, 9),
    (0, 10),
    (0, 6, 10),
    (0, 3, 6, 10, 13),
    (0, 6, 8),
]
ROOTS = (28, 31, 33, 35, 28, 31, 33, 35, 36, 31, 33, 35, 28, 31, 35, 28)


def when(bar, tick):
    return 4 * bar + Q(tick, 4) + (Q(1, 48) if tick % 2 else 0)


def drums(enhanced):
    events = []
    for i, kicks in enumerate(PULSES):

        def add(t, key, v, bar=i, **kw):
            events.append((when(bar, t), hit(key, Q(1, 9), v).param(**kw)))

        for t in kicks:
            add(t, "kick", 0.92 if t == 0 or (i == 15 and t == 8) else 0.79 if t % 2 == 0 else 0.63)
        if i == 0:
            add(3, "tom_floor", 0.42)
            add(8, "tom_floor", 0.84)
            add(13, "tom_floor", 0.62)
            continue
        if i == 12:
            for t, v in ((1, 0.27), (3, 0.43), (6, 0.66), (8, 0.81), (12, 0.9), (14, 0.48)):
                add(t, "tom_floor", v)
            continue
        if i in (4, 8, 13, 15):
            add(0, "crash", 0.61 if i != 15 else 0.48)
        stop = 8 if i == 15 else 16
        for t in range(0, stop, 2):
            if (t == 0 and i in (4, 8, 13, 15)) or (i in (3, 7, 11, 14) and t >= 10):
                continue
            v = 0.48 if t % 4 == 0 else 0.315
            if 8 <= i <= 11:
                add(t, "ride", v, ride_position=0.64)
            else:
                add(t, "hat", v, hat_openness=0.41 if t == 14 else 0.11)
        add(4, "snare", 0.82, rimshot=0.18)
        if i not in (3, 7, 11, 14, 15):
            add(12, "snare", 0.91, rimshot=0.35)
            if i % 2:
                add(9, "snare", 0.28, hit_position=0.48)
        if i in (2, 6, 9):
            add(15, "tom_floor", 0.58)
        if i in (3, 7, 11, 14):
            for t, key in [(9, "snare"), (10, "tom_hi"), (11, "tom_mid"), (13, "tom_lo"), (14, "tom_floor")]:
                add(t, key, 0.65 + 0.034 * (t - 9))
        if i == 15:
            add(7, "snare", 0.46)
            add(8, "tom_floor", 0.9)
            add(8, "crash", 0.69)
    kit = RockKit.acoustic(
        kick_rebound=0.5 if enhanced else 0.0, floor_contact=float(enhanced), shell_overheads=0.57, shell_ambience=0.23
    )
    return Track("kit", kit, gain=-1.2)(place(events, length=END))


def bass():
    events = []
    for i in range(4, 16):
        root = ROOTS[i]
        if i == 12:
            continue
        if i == 15:
            plan = [(0, 0, 4), (6, 7, 2), (8, 0, 7)]
        elif i in (7, 11, 14):
            plan = [(0, 0, 4), (6, 7, 2), (8, 12, 2)]
        elif i % 2:
            plan = [(0, 0, 2), (3, 12, 2), (6, 7, 2), (9, 0, 2), (11, 10, 2), (14, 7, 1)]
        else:
            plan = [(0, 0, 4), (6, 7, 2), (8, 12, 1), (10, 0, 3), (13, 7, 2)]
        for t, interval, width in plan:
            note = Note(root + interval, Q(width, 4) * Q(9, 10), 0.86 if not t else 0.74 if width >= 2 else 0.61)
            events.append((when(i, t), note.param(technique="finger")))
    return Track("bass", BassGuitar.studio(strike_model="travel"), gain=-3.6)(place(events, length=END))


def build(mode):
    if mode not in ("old", "new", "old-kit", "new-kit"):
        raise ValueError("invalid NOTES_TRACKS mode")
    music = drums(mode.startswith("new"))
    if not mode.endswith("-kit"):
        music = music | bass()
    return Song(
        music,
        title="Brass Tracks",
        key="E minor",
        seed=790,
        bpm=106,
        tempo=[(0, 106), (16, 109), (32, 113), (48, 106), (52, 110), (60, 101)],
        sample_rate=44100,
        loudness=-23.8,
    )


song = build(os.getenv("NOTES_TRACKS", "new"))
