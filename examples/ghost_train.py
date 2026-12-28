"""Ghost Train. A staggered blues head in D minor for piano, bass and traps."""

import os
from fractions import Fraction as Q

from notes import BassGuitar, Note, Piano, RockKit, Room, Song, Track, hit, place, snare_buzz, snare_flam, snare_roll

TAKES = ("band", "kit", "snare", "old", "studio", "bare", "close", "muted")
# The feel is triplet based. Twelve ticks make one 4/4 bar.
CHART = "--" + "ddgdaBAd" + "FECX" + "----" + "ddgdaBAd" + "d"
END = 4 * len(CHART)
CHANGES = {
    "d": (38, 41, 45, 48, (53, 60, 64)),  # Dm9
    "g": (31, 34, 38, 41, (53, 58, 62)),  # Gm7
    "a": (33, 37, 40, 43, (55, 61, 64)),  # A7
    "B": (34, 38, 41, 44, (56, 62, 65)),  # Bb7
    "A": (33, 37, 40, 43, (55, 58, 61)),  # A7b9
    "F": (29, 33, 36, 40, (52, 57, 60)),  # Fmaj7
    "E": (28, 31, 34, 38, (55, 58, 62)),  # Em7b5
    "C": (36, 40, 43, 46, (52, 58, 62)),  # C9
    "X": (33, 37, 40, 43, (55, 61, 65)),  # A7b13
}
# Tick, note, duration in triplet ticks. First answer lands on the blue fifth.
HEAD = [
    [(0, 69, 2), (2, 72, 1), (3, 74, 4), (8, 69, 1), (9, 65, 2), (11, 67, 1)],
    [(0, 68, 1), (1, 69, 3), (5, 65, 1), (6, 64, 2), (8, 62, 3)],
    [(0, 65, 2), (2, 67, 1), (3, 70, 4), (8, 74, 1), (9, 72, 2), (11, 70, 1)],
    [(0, 69, 4), (5, 67, 1), (6, 65, 2), (8, 64, 1), (9, 62, 2)],
    [(2, 64, 1), (3, 69, 2), (5, 72, 1), (6, 73, 3), (9, 76, 2)],
    [(0, 77, 2), (2, 74, 1), (3, 70, 2), (6, 68, 3), (11, 65, 1)],
    [(0, 64, 2), (2, 67, 1), (3, 70, 2), (5, 69, 1), (6, 67, 2), (9, 61, 2)],
    [(0, 62, 4), (5, 65, 1), (6, 69, 3)],
]
MIDDLE = [
    [(0, 72, 5), (5, 69, 1), (6, 76, 3), (9, 72, 2)],
    [(0, 70, 3), (3, 67, 2), (5, 65, 1), (6, 64, 5)],
    [(0, 62, 2), (2, 64, 1), (3, 67, 4), (8, 70, 1), (9, 74, 3)],
    [(0, 73, 4), (5, 69, 1), (6, 65, 2), (8, 64, 1), (9, 61, 1)],
]
RETURN = [
    HEAD[0],
    [(0, 68, 1), (1, 69, 2), (3, 77, 2), (5, 76, 1), (6, 74, 4)],
    HEAD[2],
    [(0, 69, 3), (3, 65, 2), (5, 69, 1), (6, 72, 2), (8, 74, 1), (9, 77, 2)],
    [(0, 76, 3), (5, 73, 1), (6, 69, 2), (8, 67, 1), (9, 64, 3)],
    [(0, 65, 2), (2, 68, 1), (3, 70, 3), (6, 74, 4), (11, 77, 1)],
    [(0, 76, 2), (2, 74, 1), (3, 73, 3), (6, 69, 2), (8, 67, 1), (9, 64, 2)],
    [(0, 65, 2), (2, 69, 1), (3, 74, 4), (9, 69, 1), (10, 65, 1), (11, 64, 1)],
    [(0, 62, 7)],
]


def at(bar, tick, delay=0):
    return 4 * bar + Q(tick, 3) + Q(delay, 1000)


def keyboard():
    out = []
    for bar, melody in enumerate([[], []] + HEAD + MIDDLE + [[]] * 4 + RETURN):
        if not melody:
            continue
        stride = bar in (10, 11, 12, 13)
        strength = 0.87 if stride else 1.04 if bar >= 18 else 0.95
        for j, (tick, key, n) in enumerate(melody):
            pulse = 0.77 if n >= 3 else 0.68 if tick % 3 == 0 else 0.60
            if bar == 26:
                pulse = 0.68
            out.append(
                (at(bar, tick, 8 + 4 * (j % 3)), Note(key, Q(n, 3) * (0.94 if n >= 3 else 0.78), pulse * strength))
            )
        colour = CHANGES[CHART[bar]][4]
        if bar == 26:
            colour = (50, 57, 65, 76)
        comp = (
            [(0, 6)]
            if bar == 26
            else [(0, 4), (8, 2)]
            if stride
            else [(0, 2), (8, 1)]
            if bar % 2 == 0
            else [(2, 2), (9, 2)]
        )
        for tick, n in comp:
            if bar in (9, 13, 25) and tick > 5:
                continue
            for j, k in enumerate(colour):
                if any((t <= tick + n and t + w >= tick and abs(k - p) < 2) for t, p, w in melody):
                    continue
                out.append((at(bar, tick, 6 * j), Note(k, Q(n, 3) * 0.84, (0.49 - 0.025 * j) * strength)))
    model = Piano.grand(
        register_model="balanced", damper_model="graded", key_return=1.0, restrike=1.0, repetition_damping=1.0,
        board_bloom=float(os.environ.get("NOTES_GHOST_BLOOM", "0")),
    )
    return Track("piano", model, pan=0.085, gain=15.4, fx=(Room(decay=0.77, damp=0.59, mix=0.13),))(
        place(out, length=END)
    )


def bass():
    out = []
    for bar, key in enumerate(CHART):
        if key == "-":
            continue
        root, third, fifth, seven, _ = CHANGES[key]
        following = CHANGES.get(CHART[(bar + 1) % len(CHART)], CHANGES["d"])[0]
        if bar == 26:
            plan = [(0, 38, 6, 0.86)]
        elif bar in (9, 13, 25):
            plan = [(0, root, 3, 0.8), (3, fifth, 2, 0.63), (6, root, 2, 0.74)]
            if bar != 13:
                plan.append((9, third, 2, 0.59))
        elif bar in (10, 11, 12):
            plan = [(0, root, 5, 0.65), (6, fifth, 3, 0.62), (9, seven, 2, 0.54)]
        elif bar >= 18 or bar in (4, 5):
            plan = [(0, root, 3, 0.81), (3, third, 3, 0.66), (6, fifth, 3, 0.72), (9, following + 1, 3, 0.63)]
        else:
            plan = [
                (0, root, 4, 0.79),
                (5, root, 1, 0.48),
                (6, fifth, 3, 0.74),
                (9, seven, 2, 0.59),
                (11, following - 1, 1, 0.54),
            ]
        for t, p, length, v in plan:
            mode = "mute" if length == 1 else "finger"
            out.append((at(bar, t), Note(p, Q(length, 3) * 0.88, v).param(technique=mode)))
    obj = BassGuitar.studio(strike_model="travel")
    return Track("bass", obj, gain=-2.5)(place(out, length=END))


def snare(take):
    notes = []

    def tap(b, t, v, pos=0.12, pressure=0.0, rim=0.0, style="", late=0):
        time = at(b, t, late)
        if style == "flam":
            time -= Q(1, 16)
            obj = snare_flam(vel=v, grace=0.56)
        elif style == "buzz":
            obj = snare_buzz(vel=v)
        else:
            obj = hit("snare", Q(1, 12), v)
        add(time, obj, pos, pressure, rim)

    def add(time, obj, pos, pressure=0.0, rim=0.0):
        if take != "old":
            obj = obj.param(hit_position=pos, snare_mute=1.0 if take == "muted" else pressure, rimshot=rim)
        notes.append((time, obj))

    tap(0, 0, 0.79)
    tap(0, 2, 0.44, 0.73)
    tap(0, 3, 0.68, 0.34, 0.5)
    tap(0, 6, 0.81, style="flam")
    tap(0, 9, 0.63, 0.52, style="buzz")
    tap(1, 0, 0.72, 0.72)
    tap(1, 3, 0.84, 0.16, 0.0, 0.61)
    add(at(1, 6), snare_roll(1.75, hits=23, vel=0.27, end_vel=0.74, seed=154), 0.52)
    for bar in (*range(2, 14), *range(18, 26)):
        if bar in (10, 11, 12):
            tap(bar, 3, 0.60, 0.36, 0.5)
            tap(bar, 9, 0.72, 0.27, 0.12, late=16)
            if bar == 12:
                tap(bar, 11, 0.44, 0.74)
            continue
        if bar in (9, 13, 25):
            tap(bar, 3, 0.77, 0.13, style="flam")
            tap(bar, 6, 0.78, 0.32, 0.0, 0.63)
            if bar == 9:
                tap(bar, 9, 0.64, 0.44, style="buzz")
            if bar == 25:
                add(at(25, 9), snare_roll(0.94, hits=12, vel=0.36, end_vel=0.79, seed=92), 0.29)
            continue
        high = bar >= 18
        if bar % 2:
            tap(bar, 2, 0.44, 0.63, 0.11)
        tap(bar, 3, 0.84 if high else 0.76, 0.14, 0.0, 0.48 if high else 0.15, "flam" if bar in (6, 20, 24) else "", 16)
        if bar % 4 != 3:
            tap(bar, 5, 0.45, 0.48, 0.21)
        if bar % 4 == 0:
            tap(bar, 8, 0.52, 0.67)
        tap(bar, 9, 0.87 if high else 0.79, 0.22, 0.0, 0.68 if bar in (5, 8, 21, 23) else 0.22, late=21)
        if bar % 4 == 3:
            tap(bar, 11, 0.50, 0.69, 0.32)
    # Four unaccompanied bars. Two palm depths answer the open stroke.
    for i, depth in enumerate((0.0, 0.5, 1.0)):
        tap(14, 3 * i, 0.8, 0.13, depth)
        tap(14, 3 * i + 2, 0.58, 0.55, depth)
    tap(14, 9, 0.85, 0.24, style="flam")
    tap(15, 0, 0.75, 0.49, style="buzz")
    tap(15, 3, 0.68, 0.38, style="buzz")
    tap(15, 6, 0.83, 0.09, 0.0, 0.76)
    tap(15, 8, 0.51, 0.73)
    tap(15, 9, 0.79, 0.09, style="flam")
    tap(15, 11, 0.48, 0.61)
    add(at(16, 0), snare_roll(4, hits=52, vel=0.23, end_vel=0.74, seed=711), 0.52)
    tap(17, 0, 0.88, 0.12, 0.0, 0.84)
    tap(17, 3, 0.63, 0.62, 1.0)
    tap(17, 5, 0.45, 0.49, 0.5)
    tap(17, 6, 0.79, 0.26, style="flam")
    tap(17, 9, 0.82, 0.16, style="flam")
    tap(26, 0, 0.84, 0.18, 0.0, 0.48, "flam")
    return place(notes, length=END)


def rhythm():
    notes = []

    def drum(b, t, key, v, **kw):
        notes.append((at(b, t), hit(key, Q(1, 12), v).param(**kw)))

    for bar in range(1, len(CHART)):
        if 14 <= bar < 18:
            continue
        drum(bar, 0, "kick", 0.85 if bar >= 18 else 0.72)
        if bar == 26:
            drum(bar, 0, "crash", 0.50)
            break
        if bar == 1:
            drum(bar, 3, "pedal_hat", 0.46)
            continue
        rest = bar in (9, 13, 25)
        if bar % 2 == 0 and bar not in (10, 12):
            drum(bar, 5, "kick", 0.54)
        drum(bar, 6, "kick", 0.66)
        if bar in (2, 18):
            drum(bar, 0, "crash", 0.46)
        for t in (0, 3, 5, 6, 9, 11):
            if (rest and t > 6) or (bar in (2, 18) and t == 0):
                continue
            v = 0.48 if t in (3, 9) else 0.38 if t in (0, 6) else 0.29
            if bar >= 18 or 10 <= bar <= 12:
                drum(bar, t, "ride", v, ride_position=0.61)
                if t in (3, 9):
                    drum(bar, t, "pedal_hat", 0.43)
            else:
                drum(bar, t, "hat", v, hat_openness=0.28 if t == 11 else 0.08)
        if bar == 9:
            drum(bar, 8, "tom_hi", 0.56)
            drum(bar, 11, "tom_floor", 0.68)
    return place(notes, length=END)


def build(take):
    if take not in TAKES:
        raise ValueError(take)
    live = take in ("band", "snare", "kit")
    obj = RockKit.acoustic(
        snare_model="studio" if take == "studio" else "club",
        wires=0.0 if take == "bare" else 0.8,
        shell_overheads=0.49 if live else 0.0,
        shell_ambience=0.23 if live else 0.0,
    )
    if take == "old":
        obj = RockKit(resonant_snare=True, wire_brightness=0.32, rimshot=0.16)
    music = Track("snare", obj, gain=-0.8)(snare(take))
    if take in ("band", "kit"):
        music = music | Track("kit", obj, gain=-1.7)(rhythm())
    if take == "band":
        music = music | bass() | keyboard()
    return Song(
        music,
        bpm=116,
        title="Ghost Train",
        key="D minor",
        seed=3721,
        sample_rate=44100,
        loudness=-23.0,
        tempo=[
            (0, 116),
            (8, 119),
            (24, 121),
            (40, 112),
            (52, 109),
            (56, 115),
            (64, 119),
            (72, 123),
            (88, 121),
            (100, 114),
            (103, 97),
            (104, 90),
        ],
    )


song = build(os.environ.get("NOTES_GHOST", "band"))
