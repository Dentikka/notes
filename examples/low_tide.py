"""Low Tide. A guitar call in 6/8 answered by the whole trio."""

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
)

# Bass root, then lead gestures in sixteenths. The second half of the
# opening call moves to the upper strings before the low reprise.
CHART = [
    (33, "45:3 52:2 55:1 57s:4 60:1 62h:1"),
    (29, "60:5 57:1 53:3 52:2 -:1"),
    (36, "48:3 55:2 60:1 64:4 62:2"),
    (31, "59:3 57:2 55:1 50:3 -:2 52:1"),
    (33, "45:3 52:2 55:1 57s:4 60:1 62h:1"),
    (29, "65:5 64:1 60:3 57:2 -:1"),
    (38, "50:2 57:1 62:3 65:3 64h:1 62h:2"),
    (28, "59:3 56:2 52:1 40:3 -:3"),
    (29, "65s:4 67h:2 69:5 67:1"),
    (31, "67b:6 67:2 64:2 62:2"),
    (33, "64:3 69:2 72:1 76:4 74h:2"),
    (36, "72:5 67:1 64:3 -:1 64:1 67h:1"),
    (38, "69:4 72:2 74s:6"),
    (29, "77:5 76h:1 72:2 69:2 65:2"),
    (28, "64:3 59:2 56:1 52:3 -:3"),
    (33, "45:3 52:2 55:1 57s:4 60:1 62h:1"),
    (31, "59:3 57:2 55:1 52:3 47:2 -:1"),
    (33, "45:12"),
]
END = 3 * len(CHART)


def melody():
    events = []
    for bar, (_, line) in enumerate(CHART):
        tick = 0
        string = None
        for word in line.split():
            token, count = word.split(":")
            n = int(count)
            if token != "-":
                key = int(token.rstrip("hsb"))
                if not token.endswith("h"):
                    string = next(i for i, lo in enumerate((71, 65, 60, 54, 49, 40), 1) if key >= lo)
                assert 0 <= key - (64, 59, 55, 50, 45, 40)[string - 1] <= 19
                settings = dict(string=string, pick_hardness=0.46 if key >= 60 else 0.57)
                if token.endswith("h"):
                    settings.update(legato=True, source_gain_db=0.8)
                if token.endswith("s"):
                    settings.update(slide=-2.0, slide_time=0.095)
                if token.endswith("b"):
                    settings.update(bend=2.0, bend_start=0.14, bend_time=0.27)
                if n >= 4:
                    settings.update(vibrato=0.115 if key >= 60 else 0.064, vibrato_rate=5.1, vibrato_delay=0.29)
                strength = 0.86 if tick in (0, 6) else 0.72 if n > 1 else 0.61
                if bar < 2:
                    strength *= 0.87
                duration = Q(n, 4) - Q(1, 48)
                events.append((bar * 3 + Q(tick, 4), Note(key, duration, strength).param(**settings)))
            tick += n
        assert tick == 12
    mic = os.environ.get("NOTES_TIDE_MIC", "1") == "1"
    guitar = SingleCoilGuitar.dual_pick(
        amplified=False,
        linked_stops=True,
        pick_softness=1.0,
        pick_focus=float(os.environ.get("NOTES_TIDE_FOCUS", "0")),
        sympathetic_model="extended",
        sympathetic=1.27,
        pick_return=0.31,
    )
    effects = (
        TwoStageDrive.rodent(input_db=-35.5),
        Cabinet(model="stack_mic" if mic else "stack", tone=0.16, room=0.0),
        Filter(cutoff=3850.0),
        Filter(kind="peak", cutoff=2150.0, gain_db=-7.5, q=0.92),
        Fader(
            points=[
                (0, -1.2),
                (6, -0.4),
                (12, 0.35),
                (21, 1.0),
                (24, -0.35),
                (35, 0.32),
                (39, 1.0),
                (45, 0.08),
                (51, 0.6),
                (53.95, -3.0),
            ]
        ),
        Delay(time=0.75, mix=0.094, feedback=0.21, tone=2050.0),
        Room(size=0.62, decay=1.35, damp=0.59, mix=0.16),
    )
    return Track("electric", guitar, gain=3.8, pan=0.055, fx=effects)(place(events, length=END))


def rhythm():
    bass, drums = [], []

    def drum(t, key, v, **settings):
        drums.append((3 * i + Q(t, 4), hit(key, Q(1, 10), v).param(**settings)))

    for i, (root, _) in enumerate(CHART):
        if i < 2:
            continue
        fill = i in (7, 14)
        plan = [(0, root, 5, 0.82), (6, root + 7, 3, 0.68), (10, root + 12, 2, 0.61)]
        if i in (2, 3, 17):
            plan = [(0, root, 10, 0.79)]
        elif fill:
            plan = [(0, root, 5, 0.85), (6, root, 2, 0.73)]
        elif 8 <= i <= 13:
            plan = [(0, root, 7, 0.85), (8, root + 7, 2, 0.66), (10, root + 12, 2, 0.72)]
        for t, key, n, v in plan:
            bass.append((3 * i + Q(t, 4), Note(key, Q(n, 4) * 0.93, v).param(technique="finger")))
        if i < 4:
            continue
        if i in (4, 8, 12, 15, 17):
            drum(0, "crash", 0.62 if i != 17 else 0.53)
        drum(0, "kick", 0.9)
        if i == 17:
            continue
        drum(6, "snare", 0.85, rimshot=0.28, hit_position=0.13)
        if fill:
            for t, k in [(8, "tom_hi"), (9, "tom_mid"), (10, "tom_lo"), (11, "tom_floor")]:
                drum(t, k, 0.66 + 0.06 * (t - 8))
        else:
            drum(8 if i % 2 else 4, "kick", 0.71)
            if i % 2:
                drum(11, "kick", 0.58)
        for t in range(0, 8 if fill else 12, 2):
            if t == 0 and i in (4, 8, 12, 15):
                continue
            v = 0.51 if t in (0, 6) else 0.32 if t in (2, 8) else 0.39
            if 8 <= i <= 13:
                drum(t, "ride", v, ride_position=0.64)
            else:
                drum(t, "hat", v, hat_openness=0.29 if t == 10 else 0.13)
    return Track("bass", BassGuitar.studio(strike_model="travel"), gain=-3.2)(place(bass, length=END)) | Track(
        "kit", RockKit.acoustic(shell_overheads=0.61, shell_ambience=0.25), gain=-1.05
    )(place(drums, length=END))


song = Song(
    melody() | rhythm(),
    title="Low Tide",
    bpm=92,
    meter="6/8",
    key="A minor",
    seed=513,
    sample_rate=44100,
    tempo=[(0, 89), (6, 92), (12, 96), (21, 91), (24, 99), (36, 102), (42, 92), (45, 96), (48, 89), (51, 72)],
    loudness=-21.0,
)
