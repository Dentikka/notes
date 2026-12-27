"""Airmail. A waltz passed from guitar to violin, cello and grand piano."""

from fractions import Fraction

from notes import Cello, Note, Piano, Room, Song, SteelGuitar, Track, Violin, cat, place

# G, D/F#, E minor, B minor, C, G/B, A minor, D7.
HARMONY = tuple("GFEBCIADGFEBCADGEBCGACDXGFEBCADG")
# Guitar bass to treble. Bass string is 6 below A, otherwise 5.
GRIPS = {
    "G": (43, 50, 55, 59, 67),
    "F": (42, 50, 57, 62, 66),
    "E": (40, 52, 55, 59, 64),
    "B": (47, 54, 59, 62, 66),
    "C": (48, 52, 55, 60, 64),
    "I": (47, 50, 55, 59, 67),
    "A": (45, 52, 57, 60, 64),
    "D": (50, 54, 57, 60, 66),
    "X": (47, 51, 57, 59, 66),
}
LENGTH = 3 * len(HARMONY)

# Each pair of bars is a single legato phrase with an optional bow change.
HIGH = [
    "",
    "",
    "64/3 67/1 71/2 +74/4 71/2",
    "69/3 71/1 72/2 +69/4 66/2",
    "67/3 71/1 74/2 +78/3 76/1 74/2",
    "71/4 67/2 +66/3 69/1 71/2",
    "72/3 71/1 67/2 +64/2 67/2 69/2",
    "66/4 62/2 +67/6",
    "",
    "",
    "",
    "69/4 72/2 +71/3 69/1 66/2",
    "67/3 71/1 74/2 +78/3 81/1 78/2",
    "79/4 76/2 +74/2 71/2 66/2",
    "67/2 71/1 72/3 +76/3 74/1 72/2",
    "69/2 66/2 62/2 +67/6",
]
LOW = [
    "",
    "52/3 55/1 59/2 +62/4 59/2",
    "48/6 +47/6",
    "45/6 +50/6",
    "43/6 +42/6",
    "40/6 +47/6",
    "48/6 +45/6",
    "50/4 54/2 +55/6",
    "52/3 55/1 59/2 +62/3 59/1 54/2",
    "55/3 59/1 60/2 +59/4 55/2",
    "57/2 60/2 64/2 +67/3 64/1 60/2",
    "50/3 54/1 57/2 +51/4 54/2",
    "55/6 +54/6",
    "52/4 55/2 +47/6",
    "48/4 52/2 +45/4 52/2",
    "50/4 54/2 +43/6",
]


def arco(high):
    phrases = []
    for i, words in enumerate(HIGH if high else LOW):
        if not words:
            continue
        name = f"line-{int(high)}-{i}"
        strength = (68, 74, 63, 77, 73, 71, 79, 64, 69, 71, 81, 73, 79, 84, 72, 61)[i] / 100.0
        if not high and i not in (1, 8, 9, 10):
            strength *= 0.73
        notes = []
        for word in words.split():
            pitch, width = map(int, word.lstrip("+").split("/"))
            n = Note(pitch, Fraction(width, 2), strength * (0.88 if width < 3 else 1.0))
            if high:
                n = n.param(violin_string="G" if pitch < 62 else "D" if pitch < 69 else "A" if pitch < 76 else "E")
            if word.startswith("+"):
                n = n.rebow(name, brake=0.069, recovery=0.11, residual_db=-12.0)
            notes.append(n)
        assert sum(int(x.split("/")[1]) for x in words.split()) == 12
        phrase = cat(notes).slur(name, transition=0.028, dip_db=1.9, dip_time=0.061)
        end = -21.0 if i == 15 else -5.0 if i in (3, 7, 11, 14) else -2.6
        shape = [(0, -2.8), (0.23, 0.4), (0.42, 1.6), (0.68, 0.75 if i % 2 else 1.8), (0.85, -0.7), (1.0, end)]
        phrases.append((6 * i, phrase.bow_dynamics(shape)))
    return place(phrases, length=LENGTH)


def steel():
    notes = []
    for bar, s in enumerate(HARMONY):
        if 16 <= bar < 24:
            continue
        grip = GRIPS[s]
        shape = (0, 1, 2, 4, 3, 2) if bar % 2 == 0 else (0, 2, 3, 4, 2, 3)
        if bar in (3, 7, 15, 27):
            shape = (0, 2, 4, 3)
        if bar in (10, 11, 12, 13, 28, 29, 30):
            shape = (0, 2, 3)
        if bar == 31:
            shape = (0, 1, 2, 3, 4)
        for j, index in enumerate(shape):
            wire = (6 if grip[0] < 45 else 5) if index == 0 else 5 - index
            delay = 0.071 * j if bar == 31 else j * 0.5 + (0.011 if j % 2 else 0.0)
            width = min(2.94 - delay, 2.4 if bar == 31 else (1.43 if j == 0 else 1.12))
            strength = (0.63, 0.43, 0.5, 0.61, 0.48, 0.41)[j] * (1.09 if bar < 4 else 0.9 if bar < 16 else 0.94)
            n = Note(grip[index], Fraction(str(round(width, 3))), strength).param(string=wire, pick_hardness=0.375)
            notes.append((3 * bar + Fraction(str(round(delay, 3))), n))
    return place(notes, length=LENGTH)


def grand():
    notes = []

    def put(bar, tick, pitch, gate, touch):
        n = Note(pitch, Fraction(str(gate)), touch)
        notes.append((3 * bar + Fraction(str(tick)), n))

    for bar in (0, 1, 3, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30, 31):
        g = GRIPS[HARMONY[bar]]
        if bar in (0, 1, 3, 7):
            if bar == 0:
                continue
            for j, key in enumerate({1: (74, 69), 3: (66, 62), 7: (69, 66)}[bar]):
                put(bar, 1.5 + j * 0.5, key, 0.85, 0.53 - j * 0.058)
        elif bar == 31:
            for j, p in enumerate((43, 50, 59, 62, 71)):
                put(bar, 0.03 * j, p, 2.78, 0.53 - 0.03 * j)
        elif 16 <= bar < 24:
            put(bar, 0, g[0] - 12, 1.58, 0.59)
            for k in (1.0, 2.0):
                put(bar, k, g[2] + 12, 0.62, 0.48 if k == 1.0 else 0.408)
                put(bar, k + 0.017, g[4] + 12, 0.74, 0.535 if k == 1.0 else 0.45)
        else:
            put(bar, 0, g[0] - 12, 1.61, 0.56 if bar < 24 else 0.59)
            put(bar, 1, g[1] + 12, 0.9, 0.42)
            put(bar, 1.014, g[3] + 12, 1.1, 0.443)
    for bar, melody in (
        (16, (83, 79, 76)),
        (17, (78, 74, 71)),
        (18, (72, 76, 79)),
        (19, (83, 81, 79)),
        (20, (81, 84, 88)),
        (21, (86, 84, 79)),
    ):
        for j, p in enumerate(melody):
            put(bar, 0.48 + j, p, 0.451, 0.56 + 0.057 * (j == 2))
    return place(notes, length=LENGTH)


def build():
    room = Room(size=0.66, decay=1.68, mix=0.176, damp=0.56)
    f = Violin.concert(bow_texture=1.0, attack=0.071, release=0.28, vibrato=0.107, vibrato_rate=5.44)
    c = Cello.stopped(
        cello_model="chamber", bow_texture=1.0, attack=0.1, release=0.36, vibrato=0.082, vibrato_rate=4.78
    )
    h = Piano.grand(
        register_model="balanced", damper_model="graded", key_return=1.0, restrike=1.0, repetition_damping=1.0
    )
    g = SteelGuitar.responsive(sympathetic=0.46)
    song = Track("steel", g, gain=2.2, pan=-0.21, fx=(room,))(steel())
    song = song | Track("cello", c, gain=-4.0, pan=0.11, fx=(room,))(arco(False))
    song = song | Track("violin", f, gain=-4.0, pan=-0.08, fx=(room,))(arco(True))
    song = song | Track("piano", h, gain=15.0, pan=0.21, fx=(room,))(grand())
    return Song(
        song,
        title="Airmail",
        meter="3/4",
        key="G major",
        seed=619,
        sample_rate=44100,
        bpm=91,
        loudness=-21.5,
        tempo=[
            (0, 91),
            (6, 94),
            (11, 88),
            (12, 92),
            (22, 86),
            (24, 94),
            (36, 98),
            (45, 89),
            (47, 81),
            (48, 90),
            (54, 95),
            (60, 101),
            (66, 92),
            (70, 86),
            (72, 96),
            (78, 99),
            (84, 91),
            (90, 84),
            (92, 74),
            (93, 66),
        ],
    )


song = build()
