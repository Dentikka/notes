"""Breakwater Engines. A low-string call opens into a long high chorus."""

import os
from fractions import Fraction as Q

from notes import (
    BassGuitar,
    Cabinet,
    Delay,
    Filter,
    Note,
    RockKit,
    Room,
    SingleCoilGuitar,
    Song,
    Track,
    TwoStageDrive,
    hit,
    place,
)

ROOTS = {"e": 28, "g": 31, "c": 36, "d": 38, "a": 33, "b": 35}
CHART = "egeb ecde cgab cgde cgab aecb ecgd acbb cgde cdbe e".replace(" ", "")
# Groups begin with a picked note. The other pitches are played on that same string.
HOOK = [
    "2:71/5,69/1,67/2 2:64/6 -:0/2",
    "1:74/3,76/1 1:79/6,76/2 2:71/4",
    "1:78/6,76/2 1:74/3,71/1 2:69/4",
    "2:67/4,69/2,71/2 2:64/6 -:0/2",
]
LINES = [
    "",
    "",
    "",
    "-:0/10 3:59/2,62/2,64/2",
    "2:67/3,69/1,67/4 2:64/6 -:0/2",
    "2:64/4 3:60/3,62/1 3:64/4 -:0/4",
    "3:62/2,64/2 2:66/4 2:69/5,67/1,66/2",
    "2:64/7 -:0/3 3:59/2,62/2,64/2",
    "2:67/4,69/2 2:72/6 2:71/2,69/2",
    "2:67/3 2:71/5 1:74/4,71/2 -:0/2",
    "2:69/5,71/1,72/2 2:76/4 2:72/3,71/1",
    "2:66/4,69/2 2:71/4 1:75/4 -:0/2",
    *HOOK,
    "1:79/4,76/2 1:72/6,74/2,76/2",
    "1:74/5,71/3 2:67/4 2:71/4",
    "1:76/3,77/1 1:76/2,74/2 2:72/4,69/4",
    "2:71/8 2:66/3,63/1 3:59/3 -:0/1",
    "3:60/5,62/1,64/4 -:0/6",
    "2:67/4,64/6 -:0/6",
    "2:64/4,67/2 2:72/4,71/1,69/3 -:0/2",
    "2:66/5,63/3 3:59/2,62/2,64/4",
    "3:59/2,62/1,64/3 2:67/2,69/1,71/3 1:74/2,76/2",
    "1:79/5,76/2 1:72/3,74/2,76/4",
    "2:71/2,69/2,67/2 2:71/2 1:74b/6 -:0/2",
    "1:78/3,76/1,74/3 2:69/1,71/3 1:74/2,76/3",
    "1:81/4,79/2,76/2 1:81/5,79/1,76/2",
    "1:79/3,76/1 1:72/2,74/2 1:76/4 1:79/4",
    "1:78/2,76/2,75/2 2:71/2 1:75/2,76/2,78/4",
    "1:81b/6 1:78/3,75/1 2:71/3 -:0/3",
    *HOOK,
    "1:79/5,76/1 1:72/4 1:76/4,74/2",
    "1:78/4,76/1,74/3 2:69/4 1:74/4",
    "2:71/4,69/2 2:66/2,63/3 3:59/2,62/1,64/2",
    "1:76/10 1:74/2,71/4",
    "2:64/14 -:0/2",
]
END = 4 * len(LINES)


def electric(*, lead=False):
    setting = os.getenv("NOTES_BREAKWATER", "both")
    if setting not in ("both", "riff", "bridge"):
        raise ValueError("NOTES_BREAKWATER must be both, riff or bridge")
    return SingleCoilGuitar.dual_pick(
        bridge_only=setting == "bridge" or (setting == "riff" and not lead),
        amplified=False,
        linked_stops=True,
        fret_response=1.0,
        pick_softness=1.0,
        pick_focus=1.0,
        length_loss=1.0,
        wire_dispersion=1.0,
        wound_loss=1.0,
        b_string_loss=1.0,
        pick_return=0.31,
        upper_balance=float(os.getenv("NOTES_UPPER_BALANCE", "0")) if lead and setting != "bridge" else 0.,
    )


def amp(lead):
    return (
        TwoStageDrive.rodent(input_db=-35.5 if lead else -38.0),
        Cabinet(model="stack_mic", tone=0.16 if lead else 0.11, room=0.0),
        Filter(cutoff=3850.0 if lead else 3200.0),
        Filter(kind="peak", cutoff=2300.0, gain_db=-7.5, q=0.92),
    )


def melody():
    events = []
    for i, line in enumerate(LINES):
        if not line:
            continue
        pos = 0
        for group in line.split():
            string, items = group.split(":")
            for j, item in enumerate(items.split(",")):
                token, n = item.split("/")
                n = int(n)
                k = int(token.rstrip("b"))
                if string != "-":
                    opts = dict(string=int(string), legato=bool(j), pick_hardness=0.45)
                    if n >= 4:
                        opts.update(vibrato=0.115, vibrato_rate=5.2, vibrato_delay=0.29)
                    if token.endswith("b"):
                        opts.update(bend=2.0, bend_start=0.07, bend_time=0.27)
                    v = (0.80 if j == 0 else 0.715) * (0.81 if 20 <= i < 24 else 1.0)
                    events.append((4 * i + Q(pos, 4), Note(k, Q(n, 4), v).param(**opts)))
                pos += n
        assert pos == 16, (i, pos)
    fx = amp(True) + (Delay(time=0.75, mix=0.105, feedback=0.21, tone=2050.0), Room(size=0.57, decay=1.21, mix=0.12))
    return Track("lead", electric(lead=True), gain=7.6, pan=0.115, fx=fx)(place(events, length=END))


def band():
    riff, bass, drums = [], [], []
    for i, ch in enumerate(CHART):
        root = ROOTS[ch]
        chorus = 12 <= i < 20 or 32 <= i < 38
        break_ = 20 <= i < 24
        fill = i in (3, 11, 19, 23, 31, 38)

        def add(t, s, v, bar=i, **kw):
            drums.append((4 * bar + Q(t, 4), hit(s, 0.12, v).param(**kw)))

        def power(t, p, n, v, bar=i):
            string = 6 if p < 45 else 5
            for j in range(2):
                k = p + j * 7
                riff.append(
                    (
                        bar * 4 + Q(t, 4) + Q(j, 90),
                        Note(k, Q(n, 4) - 0.06, v * (1.0 - 0.19 * j)).param(string=string - j, pick_hardness=0.49),
                    )
                )

        if i == 40:
            power(0, 40, 13, 0.83)
            bass.append((4 * i, Note(28, 3.38, 0.8)))
            add(0, "kick", 0.9)
            add(0, "crash", 0.61)
            continue
        if i < 4 or i in (35, 39):
            run = [
                (0, root, 3),
                (3, root, 2),
                (6, root, 2),
                (9, root + 3 if ch == "e" else root, 2),
                (12, root + 5 if ch == "e" else root, 3),
            ]
            if fill:
                run = run[:3]
        elif break_:
            run = [(0, root, 9)]
        elif chorus:
            run = [(0, root, 6), (6, root, 4), (10, root, 5)]
        elif 24 <= i < 32:
            run = [(0, root, 6), (10, root, 4)]
        else:
            run = [(0, root, 3), (6, root, 2), (10, root, 3), (14, root, 2)]
        if fill:
            run = [r for r in run if r[0] < 10]
        for t, k, n in run:
            if not break_:
                power(t, k + 12, n, 0.76 if t == 0 else 0.62)
            if i >= 2:
                bass.append(
                    (
                        4 * i + Q(t, 4),
                        Note(k, Q(n, 4) - 0.045, 0.84 if t == 0 else 0.71).param(
                            technique="finger" if break_ else "pick"
                        ),
                    )
                )
        if i == 0:
            continue
        if i == 1:
            for t, s in [(8, "tom_hi"), (10, "tom_mid"), (12, "tom_lo"), (14, "tom_floor")]:
                add(t, s, 0.74)
            continue
        if break_ and i < 23:
            add(0, "kick", 0.61)
            add(8, "tom_floor", 0.48)
            continue
        if i in (2, 12, 16, 24, 28, 32, 36, 39):
            add(0, "crash", 0.6)
        for t, _, _ in run:
            if t != 14:
                add(t, "kick", 0.87 if not t else 0.69)
        add(4, "snare", 0.82, rimshot=0.28)
        if fill:
            for t, s in [(10, "snare"), (11, "tom_hi"), (12, "tom_mid"), (14, "tom_floor"), (15, "kick")]:
                add(t, s, 0.71 + (t - 10) * 0.03)
        else:
            add(12, "snare", 0.88, rimshot=0.38)
            if i % 2:
                add(7, "snare", 0.24)
        for t in range(0, 10 if fill else 16, 2):
            if chorus:
                add(t, "ride", 0.54 if t % 4 == 0 else 0.34, ride_position=0.64)
            else:
                add(t, "hat", 0.45 if t % 4 == 0 else 0.3, hat_openness=0.33 if t == 14 else 0.14)
    part = Track("riff", electric(), gain=1.1, pan=-0.31, fx=amp(False) + (Room(decay=0.72, mix=0.08),))(
        place(riff, length=END)
    )
    part |= Track("bass", BassGuitar.studio(strike_model="travel"), gain=-3.9)(place(bass, length=END))
    part |= Track(
        "kit",
        RockKit.acoustic(
            kick_rebound=0.5, floor_contact=1.0, floor_strike=0.72, shell_overheads=0.61, shell_ambience=0.2
        ),
        gain=-1.05,
    )(place(drums, length=END))
    return part


assert len(CHART) == len(LINES) == 41
song = Song(
    melody() | band(),
    title="Breakwater Engines",
    key="E minor",
    seed=1271,
    bpm=118,
    sample_rate=44100,
    loudness=-20.0,
    tempo=[
        (0, 116),
        (16, 118),
        (48, 122),
        (76, 116),
        (80, 105),
        (92, 113),
        (96, 121),
        (112, 125),
        (128, 122),
        (152, 116),
        (156, 104),
        (160, 86),
    ],
)
