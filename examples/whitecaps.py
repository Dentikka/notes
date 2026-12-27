"""Whitecaps. A rock siciliana with the low strings leading the chorus."""

from fractions import Fraction

from notes import (
    BassGuitar,
    Cabinet,
    Fader,
    Filter,
    Note,
    PedalDrive,
    RockKit,
    Room,
    SingleCoilGuitar,
    Song,
    Track,
    place,
)
from notes.ir.gm import GM_DRUMS

# Each digit is one eighth, the two pulses are at 0 and 3.
ROOTS = [
    37,
    37,
    33,
    35,
    37,
    35,
    33,
    32,
    37,
    35,
    33,
    40,
    30,
    33,
    35,
    32,
    33,
    35,
    37,
    37,
    33,
    35,
    32,
    32,
    37,
    35,
    33,
    40,
    30,
    35,
    37,
    37,
]
THEME = [
    "-6",
    "-4 521 541",
    "564 541 521",
    "511 521 512 492",
    "492 521 562 591",
    "594 561 541",
    "522 541 522 491",
    "512 481 442 -1",
    "614 591 561",
    "561 592 632 591",
    "642 611 592 571",
    "561 591 642 661 681",
    "664 641 611",
    "612 591 571 562",
    "541 561 593 561",
    "511 521 511 482 -1",
    "-6",
    "-3 471 491 511",
    "524 511 491",
    "441 491 522 561 -1",
    "572 592 611 641",
    "634 591 541",
    "561 581 593 581",
    "562 512 481 -1",
    "614 591 561",
    "561 592 632 591",
    "642 611 592 571",
    "564 591 641",
    "661 681 662 641 611",
    "592 631 592 561",
    "615 -1",
    "493 -3",
]
LENGTH = 3 * len(ROOTS)


def lead():
    events = []
    for bar, words in enumerate(THEME):
        tick = 0
        for word in words.split():
            width = int(word[-1])
            if word[0] != "-":
                p = int(word[:-1])
                wire = 1 if p >= 66 else 2 if p >= 61 else 3 if p >= 56 else 4 if p >= 51 else 5 if p >= 45 else 6
                cfg = dict(string=wire, pick_hardness=0.44)
                if width >= 3:
                    cfg.update(vibrato=0.093, vibrato_rate=5.02, vibrato_delay=0.285)
                if (bar, tick) in ((2, 0), (8, 0), (11, 2), (18, 0), (21, 0), (24, 0), (30, 0)):
                    cfg.update(slide=-2.0, slide_time=0.084)
                if bar == 22 and tick == 0:
                    cfg.update(bend=1.0, bend_start=0.067, bend_time=0.157)
                if bar in (1, 7, 17, 19) and width == 1:
                    cfg.update(palm_mute=True)
                if (bar, tick) in ((9, 1), (20, 2), (25, 1)):
                    cfg.update(legato=True)
                strength = 0.82 if tick == 0 else 0.735 if width > 1 else 0.635
                note = Note(p, Fraction(50 * width - (5 if width == 1 else 8), 100), strength).param(**cfg)
                events.append((3 * bar + Fraction(50 * tick + 2, 100), note))
            tick += width
        assert tick == 6, (bar, tick)
    return place(events, length=LENGTH)


def rhythm():
    strings = []
    hits = []

    def drum(t, sound, force, **params):
        hits.append((Fraction(str(round(t, 4))), Note(GM_DRUMS[sound], 0.0625, force).param(sound=sound, **params)))

    for i, root in enumerate(ROOTS):
        t = i * 3
        chorus = 8 <= i < 16 or i >= 24
        gap = i in (7, 15, 23)
        fifth = root + 7
        nxt = ROOTS[(i + 1) % len(ROOTS)]
        if i == 31:
            plan = [(0, 37, 3.8, 0.72)]
        elif gap:
            plan = [(0, root, 1.8, 0.78), (2, root, 1.0, 0.51), (3, fifth, 1.6, 0.84), (5, nxt - 1, 0.8, 0.58)]
        elif chorus:
            plan = [(0, root, 2.7, 0.78), (3, root, 1.4, 0.74), (4.5, fifth, 0.5, 0.5), (5, root + 12, 0.92, 0.72)]
        elif i in (16, 17):
            plan = [(0, root, 4.0, 0.54), (4, fifth, 1.9, 0.45)]
        elif i % 2 == 0:
            plan = [
                (0, root, 1.6, 0.75),
                (2, fifth, 0.74, 0.56),
                (3, root + 12, 1.4, 0.72),
                (4.5, fifth, 0.48, 0.44),
                (5, root, 0.81, 0.62),
            ]
        else:
            plan = [(0, root, 2.4, 0.76), (3, fifth, 0.9, 0.57), (4, root, 0.9, 0.61), (5, nxt - 1, 0.89, 0.54)]
        for tick, key, w, vel in plan:
            string = 4 if key < 35 else 3 if key < 40 else 2 if key < 46 else 1
            mode = "mute" if w < 0.8 else "finger" if 16 <= i < 20 else "pick"
            item = Note(key, Fraction(str(round(w * 0.5, 4))), vel).param(string=string, technique=mode)
            strings.append((Fraction(str(t + tick * 0.5)), item))
        if i == 0:
            continue
        if i in (16, 17):
            drum(t + 1.53, "rim", 0.53)
            drum(t + 2.5, "pedal_hat", 0.44)
            continue
        if i in (4, 8, 12, 24, 28, 31):
            drum(t, "crash", 0.63 if chorus else 0.47)
        if i == 31:
            drum(t, "kick", 0.84)
            continue
        for j in (0, 2, 4.5) if i % 2 == 0 else (0, 2.5, 4):
            drum(t + j * 0.5, "kick", 0.86 if not j else 0.68)
        drum(t + 1.518, "snare", 0.87 if chorus else 0.76)
        if gap:
            for j, name in enumerate(("snare", "tom_mid", "tom_lo", "tom_floor")):
                drum(t + 2 + j * 0.25, name, 0.49 + 0.105 * j)
        else:
            if i % 4 == 1:
                drum(t + 2.737, "snare", 0.32)
            for j in range(6):
                strength = (0.58, 0.29, 0.4, 0.5, 0.33, 0.42)[j]
                if chorus:
                    drum(t + j * 0.5, "ride", strength * 0.81, ride_position=0.62)
                else:
                    drum(t + j * 0.5, "hat", strength, hat_openness=0.45 if j == 5 and i % 2 else 0.16)
    return place(strings, length=LENGTH), place(hits, length=LENGTH)


def build():
    low, drums = rhythm()
    instrument = SingleCoilGuitar.round_pick(amplified=False, sympathetic=0.12)
    colour = Fader(
        points=[
            (0, -1.0),
            (21, -0.5),
            (24, 0.7),
            (46, 1.0),
            (48, -3.3),
            (58, -1.7),
            (68, 0.0),
            (72, 1.4),
            (87, 1.7),
            (94, -0.5),
        ]
    )
    fx = (
        PedalDrive.rodent(mode="normal", input_db=-23.0),
        Cabinet(model="combo", room=0.0),
        Filter(cutoff=4150.0),
        colour,
        Room(size=0.55, decay=1.28, mix=0.158, damp=0.58),
    )
    kit = RockKit(
        shell_model="studio",
        shell_overheads=0.61,
        shell_ambience=0.25,
        resonant_snare=True,
        wire_brightness=0.32,
        hat_model="plates",
        hat_color=0.22,
        cymbal_model="bronze",
    )
    bass = BassGuitar.roundwound(tone=0.66, cabinet=True, clank=0.15)
    music = Track("bass", bass, gain=-3.0)(low) | Track("kit", kit, gain=-1.85)(drums)
    music = music | Track("electric", instrument, gain=-2.35, pan=0.094, fx=fx)(lead())
    return Song(
        music,
        title="Whitecaps",
        bpm=119,
        seed=910,
        sample_rate=44100,
        meter="6/8",
        key="C# minor",
        tempo=[(0, 119), (12, 121), (24, 123), (48, 113), (60, 118), (72, 124), (90, 108), (93, 92)],
        loudness=-21.5,
    )


song = build()
