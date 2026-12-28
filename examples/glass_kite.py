"""Glass Kite. Three-beat folk dance. The two bows pass one tune between them."""

import os
from fractions import Fraction as Q

from notes import Cello, Fader, Note, Room, Song, SteelGuitar, Track, Violin, cat, place, strum

# G, D/F#, Em7, Cadd9, Am, C/G, D, B7, Bm
GRIPS = {
    "G": (3, 2, 0, 0, 0, 3),
    "D": (None, None, 0, 2, 3, 2),
    "F": (2, None, 0, 2, 3, 2),
    "e": (0, 2, 2, 0, 3, 0),
    "C": (None, 3, 2, 0, 3, 0),
    "a": (None, 0, 2, 2, 1, 0),
    "B": (None, 2, 1, 2, 0, 2),
    "b": (None, 2, 4, 4, 3, 2),
    "c": (3, 3, 2, 0, 1, 0),
}
CHART = "GF" + "GFeCaDGG" + "ebCaCeDB" + "eCDGcDaD" + "GFeCaDGG" + "G"
END = 3 * len(CHART)
OPEN = (40, 45, 50, 55, 59, 64)
THEME = (
    "71/3 69/1 67/2",
    "66/4 62/2",
    "64/2 67/1 71/1 74/2",
    "72/4 67/2",
    "69/3 67/1 64/2",
    "66/2 69/2 72/2",
    "71/3 69/1 67/2",
    "62/4 66/2",
)
TURN = (
    "71/2 74/2 76/2",
    "78/3 76/1 74/2",
    "72/1 74/1 76/2 72/2",
    "69/5 71/1",
    "72/3 71/1 67/2",
    "64/2 67/2 71/2",
    "69/1 71/1 72/2 74/2",
    "75/4 71/2",
)
BRIDGE = (
    "76/4 71/2",
    "72/2 67/2 64/2",
    "66/2 69/2 74/2",
    "71/5 69/1",
    "67/4 64/2",
    "62/3 64/1 66/2",
    "69/2 67/2 64/2",
    "62/4 66/2",
)
REPRISE = (
    *THEME[:3],
    "76/3 74/1 72/2",
    "69/2 72/2 76/2",
    "78/3 76/1 74/2",
    "79/4 74/2",
    "71/3 69/1 67/2",
    "67/6",
)


def line(staff, start, rows, shift, gain, tag):
    for first in range(0, len(rows), 2):
        voice = []
        for j, s in enumerate(rows[first : first + 2]):
            t = 0
            for group in s.split():
                key, n = map(int, group.split("/"))
                strength = 1.0 if t == 0 else 0.84 if n == 1 else 0.94
                note = Note(key + shift, Q(n, 2), strength * gain)
                if j == 1 and t == 0:
                    group = "bow" if os.environ.get("NOTES_KITE_SEPARATE") == "1" else f"{tag}-{first}"
                    note = note.rebow(group, brake=0.053, recovery=0.082, residual_db=-14.0)
                voice.append(note)
                t += n
            assert t == 6
        m = cat(voice)
        if len(voice) > 1:
            m = m.slur(f"{tag}-{first}", transition=0.018, dip_db=2.3, dip_time=0.061)
            m = m.bow_dynamics([(0.0, -2.0), (0.34, 0.7), (0.56, 1.5), (0.86, -0.6), (1.0, -4.1)])
        staff.append((3 * (start + first), m))


def strings():
    low, high = [], []
    line(low, 2, THEME, -12, 0.66, "low")
    line(high, 10, TURN, 0, 0.62, "lift")
    line(low, 10, ("52/6", "47/6", "48/6", "45/6", "48/6", "52/6", "50/6", "47/6"), 0, 0.41, "shadow")
    line(low, 18, BRIDGE, -12, 0.67, "cross")
    line(high, 18, ("67/6", "64/6", "69/4 66/2", "67/6"), 0, 0.42, "thirds")
    line(high, 26, REPRISE, 0, 0.69, "home")
    line(low, 26, ("43/6", "42/6", "40/4 47/2", "48/6", "45/6", "50/4 48/2", "47/6", "50/6", "43/6"), 0, 0.49, "ground")
    space = Room(size=0.54, mix=0.175, decay=1.47, damp=0.56)
    shape = Fader(
        points=[
            (0, -1.0),
            (6, -0.4),
            (17, 1.0),
            (29, -0.9),
            (32, -0.4),
            (48, 1.4),
            (54, 0.7),
            (67, -2.0),
            (77, -0.7),
            (87, 0.86),
            (96, 1.54),
            (101, -0.8),
            (104.96, -11.0),
        ]
    )
    v = Violin.concert(
        vibrato=0.093,
        vibrato_rate=5.44,
        attack=0.059,
        release=0.28,
        vibrato_profile=((0.0, 0.07, 0.91), (0.28, 0.92, 1.0), (0.64, 1.04, 1.0), (1.0, 0.51, 0.94)),
    )
    release = os.environ.get("NOTES_KITE_RELEASE", "classic")
    if release not in ("classic", "long", "lift", "compact"):
        raise ValueError("NOTES_KITE_RELEASE must be classic, long, lift or compact")
    c = Cello.stopped(
        vibrato=0.082, pressure=0.49, bow_noise=0.016, bow_noise_lowpass=4200.0,
        bow_onset=float(os.environ.get("NOTES_KITE_ONSET", "0")),
        release={"classic": .18, "compact": .48}.get(release, .82),
        bow_release=1. if release in ("lift", "compact") else 0.,
    )
    return Track("violin", v, gain=-5.85, pan=-0.16, fx=(shape, space))(place(high, length=END)) | Track(
        "cello", c, gain=-5.3, pan=0.15, fx=(shape, space)
    )(place(low, length=END))


def steel():
    notes = []
    for i, c in enumerate(CHART):
        grip = GRIPS[c]
        bass = next(k for k, f in enumerate(grip) if f is not None)
        level = 0.85 if i in (0, 1, 24, 25) else 1.0 if i < 26 else 1.06
        if i == 34:
            notes.append((3 * i, strum(grip, 2.95, vel=0.6, stroke="brush")))
            continue
        if 10 <= i < 18 or 26 <= i <= 31:
            stroke = strum((None, None, None, *grip[3:]), 0.77, vel=0.55 * level, stroke="brush")
            second = strum((None, None, None, None, *grip[4:]), 0.55, vel=0.40 * level, stroke="quick", direction="up")
            notes.extend([(3 * i + 1, stroke), (3 * i + Q(201, 100), second)])
            pattern = [(0, bass, 2.65, 0.70), (1, 2, 0.75, 0.49)] if bass != 2 else [(0, bass, 2.64, 0.7)]
        else:
            mid = 2 if bass != 2 else 3
            pattern = [
                (0, bass, 2.72, 0.69),
                (1, mid, 1.41, 0.48),
                (2, 4, 0.94 if i % 2 else 1.16, 0.54),
                (3, 5, 1.30, 0.61),
            ]
            if i % 2:
                pattern.extend([(4, 4, 0.86, 0.46), (5, 3, 0.43, 0.42)])
            elif i not in (22, 24):
                pattern.append((4, 3, 0.84, 0.46))
        for t, k, gate, v in pattern:
            tone = Note(OPEN[k] + grip[k], Q(str(gate)), v * level).param(
                string=6 - k, pick_hardness=0.38 if k <= 2 else 0.41
            )
            notes.append((3 * i + Q(t, 2), tone))
    steel = SteelGuitar.concert(sympathetic=0.41)
    return Track("steel", steel, gain=-1.85, pan=0.028, fx=(Room(decay=1.1, mix=0.13, damp=0.56),))(
        place(notes, length=END)
    )


song = Song(
    steel() | strings(),
    title="Glass Kite",
    key="G major",
    meter="3/4",
    bpm=99,
    seed=451,
    sample_rate=44100,
    loudness=-21.8,
    tempo=[
        (0, 99),
        (6, 107),
        (18, 109),
        (27, 99),
        (30, 115),
        (43, 118),
        (51, 109),
        (54, 101),
        (66, 94),
        (74, 89),
        (78, 110),
        (90, 114),
        (96, 104),
        (99, 92),
        (102, 71),
    ],
)
