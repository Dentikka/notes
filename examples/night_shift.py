"""Night Shift. Power trio in five, with a rising answer to the low riff."""

import os
from fractions import Fraction as Q

from notes import (
    BassGuitar,
    Cabinet,
    Delay,
    Fader,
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
    snare_flam,
)

CHART = "EECGEEAD" + "CGDACEBD" + "EEGCADBE" + "E"
END = len(CHART) * 5
ROOT = {"E": 28, "G": 31, "C": 36, "A": 33, "D": 38, "B": 35}
# Five quarters, grouped 3 + 2. Numbers after slashes count sixteenths.
RIFF = [
    "40/3 40/1 -2 47/2 50/3 -1 52/4 55/2 54h/2",
    "40/3 40/1 -2 47/2 50/3 -1 52/2 -1 47/2 43/2 -1",
    "48/4 55/2 59/2 60h/4 55/3 -1 52/4",
    "43/3 43/1 -2 50/2 55/3 -1 59/2 57h/2 55h/2 50/2",
    "40/3 40/1 -2 47/2 50/3 -1 52/4 55/2 54h/2",
    "40/3 40/1 -2 47/2 50/3 -1 52/2 54h/2 55h/4",
    "45/4 52/2 55/2 57h/4 60/3 -1 59h/2 57h/2",
    "50/4 -2 57/2 62/4 66/4 -2 69/2",
]
SOLO = [
    "71s/7 72h/1 76/4 74h/3 72h/1 71h/4",
    "67/4 71/3 69/1 67h/4 -2 62/2 64h/4",
    "66s/6 69/2 74/4 76h/2 74h/2 69/4",
    "72/4 71h/2 69h/2 67/4 69b/6 -2",
    "72/5 76/1 79/2 76h/4 74h/2 72h/2 71h/4",
    "71/8 -2 67/2 64/3 62h/1 59/4",
    "59/3 63/1 66/4 69/3 -1 71/6 69h/2",
    "66/4 62/2 57/2 54/4 -4 50/2 47/2",
]
HOME = [
    RIFF[0],
    RIFF[1],
    "55/4 59/2 62/2 67/4 -2 64/2 62h/4",
    "60/3 60/1 -2 67/2 71/4 72h/4 67/4",
    "57/4 60/2 64/2 67/4 69h/4 72/2 71h/2",
    "69/4 66/2 62/2 57/3 -1 54/4 -4",
    "47/3 47/1 -2 54/2 57/3 -1 59/4 63/2 66/2",
    "64/6 59/2 55/3 -1 52/3 50h/1 47/2 43/2",
    "40/16 -4",
]


def lead():
    events = []
    for b, row in enumerate(RIFF + SOLO + HOME):
        tick = 0
        string = None
        for word in row.split():
            if word.startswith("-"):
                tick += int(word[1:])
                continue
            token, width = word.split("/")
            n = int(width)
            p = int(token.rstrip("hbs"))
            if not token.endswith("h"):
                string = next(i for i, lo in enumerate((71, 65, 60, 54, 49, 40), 1) if p >= lo)
            assert string and 0 <= p - (64, 59, 55, 50, 45, 40)[string - 1] <= 19, (b, word, string)
            voice = dict(string=string, pick_hardness=0.44 if p >= 59 else 0.54)
            if token.endswith("h"):
                voice.update(legato=True, source_gain_db=0.95)
            if token.endswith("s"):
                voice.update(slide=-2.0, slide_time=0.079)
            if token.endswith("b"):
                voice.update(bend=2.0, bend_start=0.12, bend_time=0.26)
            if n >= 4 and p > 52:
                voice.update(vibrato=0.093, vibrato_rate=5.28, vibrato_delay=0.22)
            gate = Q(n, 4) - Q(1, 48) if p > 52 else Q(n, 4) * (0.74 if n < 4 else 0.93)
            volume = 0.845 if tick in (0, 12) else 0.62 if n == 1 else 0.755 if n >= 3 else 0.694
            if b in (0, 1, 16, 17) and p < 45:
                volume *= 1.08
            events.append((5 * b + Q(tick, 4), Note(p, gate, volume).param(**voice)))
            tick += n
        assert tick == 20, (b, tick)
    controls = dict(
        amplified=False, sympathetic_model="extended", sympathetic=1.48, pick_return=0.31,
        linked_stops=os.environ.get("NOTES_SHIFT_LINK") == "1",
    )
    if os.environ.get("NOTES_SHIFT_DUAL") == "1":
        guitar = SingleCoilGuitar.dual_pick(pick_softness=float(os.environ.get("NOTES_SHIFT_SOFT", "0")), **controls)
    else:
        guitar = SingleCoilGuitar.flex_pick(wire_response=float(os.environ.get("NOTES_SHIFT_WIRE", "0")), **controls)
    speaker = os.environ.get("NOTES_SHIFT_CAB", "combo")
    if speaker not in ("combo", "stack", "warm", "warm_mic"):
        raise ValueError("NOTES_SHIFT_CAB must be combo, stack, warm or warm_mic")
    # Trim the presence region after the pedal for the warmer album mix.
    warm = speaker in ("warm", "warm_mic")
    cabinet = {"warm": "stack", "warm_mic": "stack_mic"}.get(speaker, speaker)
    contour = (Filter(kind="peak", cutoff=2150., gain_db=-8., q=.92),) if warm else ()
    fx = (
        TwoStageDrive.rodent(input_db=-35.0),
        Cabinet(model=cabinet, tone=.12 if warm else .5, room=0.0),
        Filter(cutoff=3850.0),
        *contour,
        Fader(
            points=[
                (0, 0.1),
                (10, -0.3),
                (29, 0.38),
                (39, 0.86),
                (43, -0.41),
                (59, -0.34),
                (61, 0.45),
                (72, 0.66),
                (79, -0.75),
                (80, 0.4),
                (99, 0.85),
                (109, 0.46),
                (115, 0.94),
                (120, 0.25),
                (124.99, -4.0),
            ]
        ),
        Delay(time=0.75, mix=0.061, feedback=0.197, tone=2140.0),
        Room(size=0.58, decay=1.06, damp=0.59, mix=0.146),
    )
    return Track("electric", guitar, gain=3.6 if warm else 1.5, pan=0.06, fx=fx)(place(events, length=END))


def foundation():
    bass, drums = [], []

    def drum(bar, t, key, v, **args):
        drums.append((5 * bar + Q(t, 4), hit(key, Q(1, 9), v).param(**args)))

    for i, c in enumerate(CHART):
        root = ROOT[c]
        fifth = root + 7
        hook = i in (0, 1, 4, 5, 16, 17)
        if i == 24:
            plan = [(0, root, 14, 0.91)]
        elif i in (15, 21):
            plan = [(0, root, 5, 0.85), (6, fifth, 2, 0.61), (8, root, 4, 0.78)]
        elif hook:
            plan = [
                (0, root, 3, 0.84),
                (3, root, 1, 0.6),
                (6, fifth, 2, 0.77),
                (8, root + 10, 3, 0.83),
                (12, root, 5, 0.87),
                (18, fifth, 2, 0.64),
            ]
        elif 8 <= i < 16:
            plan = [(0, root, 7, 0.81), (8, fifth, 3, 0.67), (12, root + 12, 4, 0.75), (16, fifth, 3, 0.56)]
        else:
            plan = [
                (0, root, 5, 0.84),
                (6, fifth, 2, 0.7),
                (8, root + 12, 3, 0.79),
                (12, root, 4, 0.87),
                (16, fifth, 2, 0.61),
                (18, ROOT[CHART[i + 1]] + 1, 2, 0.64),
            ]
        if i:
            for t, p, n, v in plan:
                note = Note(p, Q(n, 4) * 0.89, v).param(technique="finger" if 8 <= i < 16 else "pick")
                bass.append((5 * i + Q(t, 4), note))
        if not i:
            continue
        if i == 24:
            drum(i, 0, "kick", 0.92)
            drum(i, 0, "crash", 0.69)
            break
        if i == 1:
            for t, s in (
                (0, "kick"),
                (8, "tom_floor"),
                (12, "kick"),
                (16, "tom_mid"),
                (18, "tom_lo"),
                (19, "tom_floor"),
            ):
                drum(i, t, s, 0.8 if t in (0, 12) else 0.68)
            continue
        fill = i in (7, 11, 15, 21, 23)
        crash = i in (2, 4, 8, 12, 16, 20, 22)
        if crash:
            drum(i, 0, "crash", 0.56)
        for t in (0, 6, 12) if hook else (0, 6, 10, 12) if i % 2 else (0, 10, 12):
            if i in (15, 21) and t >= 10:
                continue
            drum(i, t, "kick", 0.875 if t in (0, 12) else 0.69)
        for t in (4, 8, 16):
            if (t == 4 and not hook) or (fill and t == 16):
                continue
            vel = 0.56 if t == 4 else 0.84 if t == 8 else 0.9
            drum(i, t, "snare", vel, hit_position=0.34 if t == 4 else 0.11, rimshot=0.49 if t == 16 else 0.13)
        if i in (15, 21):
            drums.append((5 * i + Q(71, 16), snare_flam(vel=0.81).param(rimshot=0.27)))
        elif fill:
            for t, k in ((15, "tom_hi"), (16, "tom_mid"), (18, "tom_lo"), (19, "tom_floor")):
                drum(i, t, k, 0.66 + 0.025 * (t - 15))
        for t in range(0, 20, 2):
            if (crash and t == 0) or (fill and t >= 14) or (i in (15, 21) and t >= 10):
                continue
            v = 0.48 if t in (0, 8, 12, 16) else 0.31
            if 8 <= i < 16:
                drum(i, t, "ride", v, ride_position=0.68)
            else:
                drum(i, t, "hat", v, hat_openness=0.33 if t == 18 else 0.13)
    low = BassGuitar.studio(strike_model="travel")
    kit = RockKit.acoustic(shell_overheads=0.61, shell_ambience=0.25)
    return Track("bass", low, gain=-3.2)(place(bass, length=END)) | Track("kit", kit, gain=-1.05)(
        place(drums, length=END)
    )


song = Song(
    lead() | foundation(),
    title="Night Shift",
    bpm=137,
    meter="5/4",
    key="E minor",
    seed=929,
    sample_rate=44100,
    loudness=-21.8,
    tempo=[
        (0, 137),
        (10, 143),
        (30, 145),
        (40, 138),
        (60, 142),
        (73, 136),
        (80, 148),
        (100, 146),
        (110, 149),
        (115, 137),
        (119, 118),
        (120, 107),
    ],
)
