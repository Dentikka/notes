"""Tangerine Radio. A Dorian fingerstyle hook over a pocket funk quartet."""

import json
import os
from fractions import Fraction as Q
from pathlib import Path

from notes import BassGuitar, EPiano, Note, RockKit, Room, Song, SteelGuitar, Track, hit, place

# Bass note, keyboard voicing and two-note guitar chop.
CHORDS = {
    "d": (38, (53, 60, 64, 69), (65, 72)),
    "g": (31, (53, 59, 64, 69), (67, 71)),
    "f": (29, (52, 57, 60, 67), (64, 69)),
    "a": (33, (55, 61, 65, 70), (67, 73)),
    "b": (34, (53, 57, 62, 69), (65, 74)),
    "c": (36, (52, 59, 62, 67), (64, 71)),
    "e": (40, (55, 59, 62, 66), (67, 74)),
    "s": (33, (55, 59, 62, 69), (67, 74)),
}
CHART = "dgdg dgf a dgbc dgsa bcf g bed a dgdg dbad".replace(" ", "")
END = len(CHART) * 4
# start and duration in sixteenths. A trailing + continues the same string.
A = "0:69:3 3:72+:2 6:74:4 11:72:1 12:69+:2 15:65:1"
B = "0:67:5 7:71:2 10:69+:2 12:64:3"
TOP = [
    A,
    B,
    "0:69:3 3:72+:2 6:74:3 10:77:2 12:76+:1 13:74+:3",
    "0:71:5 6:67:2 9:64:3 14:67:2",
    A,
    "0:67:4 5:69+:2 8:71:2 11:74:4",
    "0:76:3 3:77+:3 7:72:4 12:69:2",
    "0:70:2 2:69+:3 6:67:2 10:64:2 12:61:3",
    "0:74:6 7:77:2 10:81:5",
    "0:79:3 3:77+:1 4:76+:3 8:74:3 12:71:3",
    "0:72:3 3:74+:2 6:77:5 12:74:3",
    "0:76:4 6:72:2 9:71+:2 12:67:3",
    "0:69:2 3:72:2 6:74:3 10:77:2 13:81:3",
    "0:79:7 9:74:2 12:71:3",
    "0:69:5 7:67:2 10:62:4",
    "0:64:3 3:65+:2 6:64+:2 8:61:3",
    "",
    "",
    "",
    "",
    "0:65:3 3:69:2 6:70+:3 11:74:4",
    "0:71:3 4:67:2 7:64:4 13:67:2",
    "0:65:2 2:67+:1 3:69+:2 6:72:2 9:74+:2 12:77:2 14:76+:2",
    "0:73:4 5:70:2 8:69+:2 11:67:1 12:64:2 14:61:2",
    A,
    B,
    "0:69:3 3:72+:2 6:74:2 8:77:2 11:76+:1 12:74+:3",
    "0:71:4 6:74:2 9:79:3 12:77+:2 14:76+:2",
    "0:74:3 3:77+:2 6:81:5 12:77:3",
    "0:74:4 6:70:3 10:69+:2 13:65:3",
    "0:64:2 2:65+:1 3:67+:3 7:70:2 10:73:4",
    "0:74:3 6:69:2 10:74:5",
]


def at(i, t):
    return 4 * i + Q(t, 4) + (Q(1, 32) if t % 2 else 0)


def build():
    assert len(TOP) == len(CHART) == 32
    lead, keys, bass, kit = [], [], [], []
    for i, (name, line) in enumerate(zip(CHART, TOP, strict=True)):
        root, voicing, chop = CHORDS[name]

        def drum(t, s, v, bar=i, **kw):
            kit.append((at(bar, t), hit(s, 0.12, v).param(**kw)))

        def pluck(t, p, n, v, mode, bar=i):
            wire = 1 if p >= 46 else 2 if p >= 40 else 3 if p >= 33 else 4
            bass.append((at(bar, t), Note(p, Q(n, 4) - Q(1, 24), v).param(string=wire, technique=mode)))

        wire = None
        for token in line.split():
            tick, k, span = token.split(":")
            t, n = int(tick), int(span)
            linked = k.endswith("+")
            pitch = int(k.rstrip("+"))
            if not linked:
                wire = 1 if pitch >= 69 else 2 if pitch >= 62 else 3
            assert 0 <= pitch - (64, 59, 55)[wire - 1] <= 20
            val = (0.81 if t in (0, 6, 10) else 0.68 if n > 1 else 0.56) * (0.88 if i < 4 else 1.0)
            lead.append(
                (
                    at(i, t),
                    Note(pitch, Q(n, 4) - Q(1, 64), val).param(
                        string=wire, legato=linked, pick_hardness=0.49 if n <= 2 else 0.4
                    ),
                )
            )
        if not line:
            for t in (2, 9) if i % 2 else (3, 11):
                for j, p in enumerate(chop):
                    lead.append((at(i, t) + Q(j, 80), Note(p, 0.145, 0.49).param(string=2 - j, pick_hardness=0.61)))
        if i == 31:
            for t, v in [(0, 0.87), (6, 0.69), (10, 0.92)]:
                drum(t, "kick", v)
                pluck(t, root, 5 if t == 10 else 2, v, "finger")
            drum(10, "crash", 0.56)
            drum(10, "snare", 0.78)
        elif i >= 2:
            slap = 16 <= i < 20 or 24 <= i < 28
            stop = i in (7, 15, 23, 30)
            pluck(0, root, 2 if slap else 4, 0.82, "thumb" if slap else "finger")
            if slap:
                for t, p, n, v, style in [
                    (3, root + 12, 1, 0.61, "pop"),
                    (6, root, 2, 0.77, "thumb"),
                    (9, root + 7, 1, 0.54, "mute"),
                    (10, root + 12, 2, 0.7, "pop"),
                    (14, root, 2, 0.65, "thumb"),
                ]:
                    pluck(t, p, n, v, style)
            else:
                pluck(6, root + 7 if i % 2 else root, 2, 0.68, "mute")
                pluck(9 if i % 2 else 10, root + 12, 2, 0.7, "finger")
                if not stop:
                    nxt = CHORDS[CHART[i + 1]][0]
                    pluck(14, nxt - 1, 2, 0.63, "finger")
            drum(0, "kick", 0.9)
            drum(6, "kick", 0.77)
            if not stop:
                drum(9 if i % 2 else 10, "kick", 0.72)
            drum(4, "snare", 0.79, hit_position=0.17)
            if not stop:
                drum(12, "snare", 0.84, rimshot=0.28)
                if i % 2:
                    drum(7, "snare", 0.28, hit_position=0.65)
            elif i != 15:
                for t, s in [(11, "snare"), (12, "tom_hi"), (13, "tom_mid"), (14, "tom_floor")]:
                    drum(t, s, 0.64 + 0.05 * (t - 11))
            if i in (8, 24):
                drum(0, "crash", 0.49)
            for t in range(0, 10 if stop else 16, 2):
                if t == 0 and i in (8, 24):
                    continue
                drum(t, "hat", 0.46 if t % 4 == 0 else 0.34, hat_openness=0.39 if t == 14 else 0.10)
            if slap:
                drum(15, "hat", 0.28)
        elif i == 1:
            for t in (8, 10, 12, 14):
                drum(t, "hat", 0.23 + t * 0.012)
        if i in (16, 17):
            continue
        strikes = (
            [(0, 2), (6, 2), (10, 5)]
            if i == 31
            else [(0, 6), (10, 3)]
            if 8 <= i < 15
            else [(2, 2), (7, 2)]
            if i % 2
            else [(0, 3), (9, 2)]
        )
        for t, n in strikes:
            for j, k in enumerate(voicing):
                keys.append(
                    (at(i, t) + Q(j, 160), Note(k, n / 4 - 0.045, (0.54 if t == 0 else 0.46) * (1.0 - 0.05 * j)))
                )
    path = os.getenv("NOTES_STEEL_BALANCE")
    colour = {}
    if path:
        colour = dict(fret_balance=json.loads(Path(path).read_text()), pick_edge=(0., .8),
                      stereo_width=1.4, peak_softening=1.)
    if os.getenv("NOTES_STEEL_LEGATO") == "1":
        colour.update(legato_gap=.165, pull_off_damping=.8)
    if os.getenv("NOTES_STEEL_BEATING") == "1":
        colour.update(upper_beating=1.)
    music = Track(
        "steel",
        SteelGuitar.concert(body_coupling=(0.0, 1.0, 1.0), sympathetic=0.28, **colour),
        gain=2.6 if path else 4.2,
        pan=-0.08,
        fx=(Room(decay=0.74, mix=0.086),),
    )(place(lead, length=END))
    music |= Track(
        "tines", EPiano(tine=0.16, index=1.21, release=0.14), gain=-9.5, pan=0.24, fx=(Room(decay=0.83, mix=0.12),)
    )(place(keys, length=END))
    music |= Track("bass", BassGuitar.studio(strike_model="travel", palm_response=1.0), gain=-2.9)(
        place(bass, length=END)
    )
    music |= Track(
        "kit",
        RockKit.acoustic(kick_rebound=0.5, floor_strike=0.68, shell_overheads=0.41, shell_ambience=0.17),
        gain=-1.35,
    )(place(kit, length=END))
    return Song(
        music,
        title="Tangerine Radio",
        key="D minor",
        bpm=110,
        seed=619,
        sample_rate=44100,
        loudness=-22.2,
        tempo=[(0, 108), (8, 111), (32, 114), (60, 110), (64, 112), (88, 116), (96, 114), (120, 110), (124, 101)],
    )


song = build()
