"""Fifth Exit. Bass-led funk rock in 5/4, grouped 3 + 2."""

from fractions import Fraction

from notes import BassGuitar, Cabinet, Fader, Note, PedalDrive, RockKit, Room, SingleCoilGuitar, Song, Track, place
from notes.engine.coil import OPEN
from notes.ir import GM_DRUMS

BARS = [
    "E", "E", "E", "A", "E", "D", "C", "B",
    "E", "G", "A", "A", "C", "D", "B", "B",
    "E", "A", "E", "D", "C", "B", "E", "E",
]
ROOT = {"E": 28, "A": 33, "D": 38, "C": 36, "G": 31, "B": 35}
LENGTH = 5 * len(BARS)


# Sixteenth grid, with the backbeat slightly behind the bass.
def at(i, t):
    return Fraction(str(round(5 * i + t * 0.25, 5)))


def rhythm():
    bass, drums = [], []

    def hit(i, t, sound, v, **settings):
        drums.append((at(i, t), Note(GM_DRUMS[sound], 0.114, v).param(sound=sound, **settings)))

    for i, name in enumerate(BARS):
        root = ROOT[name]
        third = 4 if name in ("C", "B", "G", "D", "A") else 3
        fifth = 7 if root < 36 else -5
        if i in (0, 1, 2, 4, 16, 18, 22):
            line = [
                (0, 0, 2.38, 0.83),
                (3, 0, 0.91, 0.61),
                (5, 7, 1.42, 0.74),
                (8, 12, 2.2, 0.83),
                (11, 10, 0.89, 0.53),
                (12, 7, 2.8, 0.76),
                (16, 3, 1.18, 0.71),
                (18, 5, 1.6, 0.65),
            ]
        elif i in (7, 15, 21):
            line = [(0, 0, 2.5, 0.85), (6, 7, 1.4, 0.7), (10, 4, 1.25, 0.78), (12, 0, 2.65, 0.89)]
        elif i == 23:
            line = [(0, 0, 3.8, 0.87), (6, 7, 1.8, 0.74), (10, 10, 1.82, 0.77), (12, 12, 5.1, 0.89)]
        elif i in (8, 9, 10, 11, 12, 13, 14):
            line = [
                (0, 0, 5.3, 0.77),
                (6, fifth, 1.43, 0.67),
                (9, third, 2.2, 0.58),
                (12, 0, 3.1, 0.78),
                (16, 7, 2.08, 0.72),
            ]
        else:
            line = [
                (0, 0, 2.75, 0.8),
                (4, third, 1.15, 0.66),
                (6, fifth, 2.6, 0.72),
                (10, 0, 1.2, 0.62),
                (12, 0, 2.7, 0.8),
                (15, 7, 1.13, 0.6),
                (18, third, 1.49, 0.73),
            ]
        for t, interval, w, v in line:
            opt = "mute" if t in (3, 11) else "finger"
            bass.append((at(i, t), Note(root + interval, w / 4, v).param(technique=opt)))
        if not i:
            continue
        terminal = i in (7, 15, 21, 23)
        crash = i in (2, 8, 12, 16, 22)
        if crash:
            hit(i, 0, "crash", 0.49 if i != 16 else 0.62)
        kicks = (0, 6, 10, 12) if terminal else (0, 5, 8, 12, 18) if i % 2 == 0 else (0, 6, 10, 12, 15)
        if 8 <= i <= 14:
            kicks = (0, 6, 12, 16)
        for t in kicks:
            hit(i, t, "kick", 0.84 if t in (0, 12) else 0.62)
        if i == 23:
            hit(i, 12, "crash", 0.6)
            hit(i, 12.02, "snare", 0.87)
            continue
        if i in (7, 15, 21):
            for t in (6, 10, 12):
                hit(i, t + 0.046, "snare", 0.71 if t != 12 else 0.85)
            if i != 21:
                for j, sound in enumerate(("snare", "tom_hi", "tom_mid", "tom_floor")):
                    hit(i, 16 + j, sound, 0.46 + j * 0.107)
            continue
        for t in (4, 16):
            hit(i, t + 0.068, "snare", 0.73 if t == 4 else 0.8)
        if i % 2 == 1:
            hit(i, 9.07, "snare", 0.245)
        if i in (5, 11, 19):
            hit(i, 14.116, "snare", 0.29)
        for t in range(0, 20, 2):
            if t == 0 and crash:
                continue
            power = 0.43 if t in (0, 12) else 0.36 if t % 4 == 0 else 0.252
            if 8 <= i < 15:
                hit(i, t, "ride", power, ride_position=0.68 if t != 12 else 0.41)
            else:
                hit(i, t, "hat", power, hat_openness=0.51 if t == 18 and i % 2 else 0.13)
        if i == 1:
            hit(i, 19, "snare", 0.34)
    return place(bass, length=LENGTH), place(drums, length=LENGTH)


# Muted echoes between the longer notes leave the bass riff audible.
RIFF = "-:3 52m:2 55:1 57h:3 55:1 52:2 59s:4 57:2 55:2"
MELODY = [
    "-:20",
    "-:12 47m:2 50:2 51:2 -:2",
    RIFF,
    "-:2 57m:2 61:2 64:4 62:2 61:3 57:1 -:4",
    "-:3 52m:2 55:1 57h:3 59:1 62:2 64:5 62:1 59:2",
    "57:3 54:2 57:1 62s:4 -:2 66:4 64:2 62:2",
    "60:4 55:2 52:4 55:2 60:4 62:2 64:2",
    "63:3 -:3 59:2 -:2 54:2 51:3 -:5",
    "-:2 59s:3 62:1 64h:6 66:2 67:3 66:1 64:2",
    "62:4 59:2 55:3 57:1 59:2 62:6 -:2",
    "64:3 67:1 69h:5 67:1 64:2 61:4 62:2 64:2",
    "67b:8 67:2 64:2 61:3 57:2 -:3",
    "-:2 60s:4 64:2 67:3 69:1 72:6 71:2",
    "69:4 66:2 62:3 66:1 69:2 72b:6 71:2",
    "71:6 69:2 66:2 63:2 59:5 57:1 54:2",
    "51:3 -:3 54:2 -:2 57:2 59:3 -:5",
    RIFF,
    "-:2 57m:2 61:2 64:4 62:2 61:3 57:1 -:4",
    "-:3 64m:2 67:1 69h:3 67:1 64:2 71:4 69:2 67:2",
    "66:3 62:2 57:1 62s:4 64:2 66:3 69:1 66:2 62:2",
    "64:4 60:2 55:4 60:2 64:4 62:2 60:2",
    "59:3 -:3 57:2 -:2 54:2 51:3 -:5",
    "52:2 -:1 52m:1 -:1 59:2 -:1 64:3 62:1 59:3 -:1 55:2 57:2",
    "52:4 -:2 59:2 -:2 62:2 64:7 -:1",
]


def lead():
    events = []
    last = None
    for i, bar in enumerate(MELODY):
        t = 0
        for item in bar.split():
            code, length = item.split(":")
            w = int(length)
            if code != "-":
                p = int(code.rstrip("hmsb"))
                wire = 1 if p >= 67 else 2 if p >= 62 else 3 if p >= 55 else 4 if p >= 50 else 5
                if code.endswith("h"):
                    wire = last
                assert 0 <= p - OPEN[wire - 1] <= 14
                params = dict(string=wire, pick_hardness=0.5)
                if code.endswith("h"):
                    params.update(legato=True, source_gain_db=2.1)
                if code.endswith("s"):
                    params.update(slide=-2.0, slide_time=0.071)
                if code.endswith("m"):
                    params.update(palm_mute=True)
                if code.endswith("b"):
                    params.update(bend=2.0, bend_start=0.08, bend_time=0.29, vibrato=0.092, vibrato_delay=0.41)
                elif w >= 4:
                    params.update(vibrato=0.076, vibrato_delay=0.18, vibrato_rate=4.96)
                touch = 0.81 if t in (0, 12) else 0.61 if w <= 2 else 0.745
                if 8 <= i <= 14:
                    touch += 0.048
                events.append((at(i, t + 0.031), Note(p, w / 4 - (0.098 if w > 1 else 0.043), touch).param(**params)))
                last = wire
            t += w
        assert t == 20, (i, t)
    return place(events, length=LENGTH)


def build():
    assert len(BARS) == len(MELODY)
    low, percussion = rhythm()
    instrument = SingleCoilGuitar.round_pick(amplified=False, sympathetic=0.16)
    contour = Fader(
        points=[
            (0, -1.0),
            (10, 0.2),
            (34, 0.0),
            (39, -1.7),
            (40, -0.4),
            (55, 1.1),
            (70, 1.8),
            (79, -1.7),
            (80, 0.8),
            (94, 1.28),
            (105, 0.3),
            (109, -2.1),
            (110, 0.9),
            (118, 0.2),
        ]
    )
    effects = (
        PedalDrive.rodent(mode="normal", input_db=-21.0),
        Cabinet(model="combo", room=0.0),
        contour,
        Room(size=0.4, decay=0.64, mix=0.125, damp=0.58),
    )
    kit = RockKit(
        shell_model="studio",
        shell_overheads=0.61,
        shell_ambience=0.23,
        resonant_snare=True,
        wire_brightness=0.32,
        hat_model="plates",
        hat_color=0.27,
        cymbal_model="bronze",
    )
    music = Track("bass", BassGuitar.articulated(tone=0.54), gain=-4.5)(low)
    music = music | Track("kit", kit, gain=-1.85)(percussion)
    music = music | Track("electric", instrument, pan=0.1, gain=-2.1, fx=effects)(lead())
    return Song(
        music,
        bpm=123,
        meter="5/4",
        key="E minor",
        seed=821,
        title="Fifth Exit",
        sample_rate=44100,
        tempo=[
            (0, 123),
            (10, 126),
            (30, 128),
            (40, 125),
            (58, 128),
            (75, 126),
            (80, 130),
            (100, 127),
            (110, 130),
            (115, 122),
        ],
        loudness=-21.2,
    )


song = build()
