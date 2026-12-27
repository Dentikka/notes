"""After Three. A broken-beat bass solo answered by electric piano."""

import json
import os
from fractions import Fraction
from pathlib import Path

from notes import BassGuitar, Chorus, EPiano, Fader, Filter, Note, RockKit, Room, Song, Track, place
from notes.ir.gm import GM_DRUMS

BARS = tuple("BBEEBEGXDAEXBBEXGABEBEGXB")
CHANGES = {
    # root, third, fifth, seventh, colour voicing above the bass
    "B": (35, 38, 42, 45, (57, 62, 66, 73)),
    "E": (28, 32, 35, 38, (56, 62, 66, 71)),
    "G": (31, 35, 38, 42, (59, 62, 66, 69)),
    "X": (30, 34, 37, 40, (58, 61, 64, 68)),
    "D": (38, 42, 45, 49, (57, 61, 66, 76)),
    "A": (33, 37, 40, 43, (55, 61, 64, 71)),
}
LENGTH = 4 * len(BARS)


def at(bar, tick):
    # The sixteenths lean behind a straight eighth.
    return Fraction(bar * 400 + 25 * tick + (3 if tick % 2 else 0), 100)


def line(take):
    notes = []
    for bar, symbol in enumerate(BARS):
        root, third, fifth, seventh, _ = CHANGES[symbol]
        top = root + 12
        nxt = CHANGES[BARS[(bar + 1) % len(BARS)]][0]
        if bar == 24:
            plan = [(0, 35, 10, 0.88), (11, 42, 1, 0.54), (12, 47, 3, 0.71)]
        elif bar in (3, 7, 11, 15, 19, 23):
            plan = [
                (0, root, 3, 0.85),
                (3, fifth, 2, 0.66),
                (6, top, 3, 0.77),
                (10, seventh, 1, 0.66),
                (11, fifth, 1, 0.59),
                (12, third, 2, 0.68),
                (15, nxt - 1 if nxt > 28 else nxt + 1, 1, 0.55),
            ]
            if bar == 23:
                plan = [
                    (0, root, 2, 0.88),
                    (3, fifth, 2, 0.72),
                    (6, seventh, 2, 0.78),
                    (9, top, 2, 0.86),
                    (12, 34, 2, 0.7),
                ]
        elif 8 <= bar < 12 or bar in (16, 17):
            plan = [(0, root, 5, 0.82), (6, fifth, 3, 0.68), (9, seventh, 2, 0.67), (11, top, 4, 0.78)]
        elif bar % 2:
            plan = [
                (0, root, 2, 0.76),
                (2, root, 1, 0.45),
                (4, top, 2, 0.71),
                (7, seventh, 2, 0.62),
                (10, fifth, 2, 0.78),
                (12, third, 2, 0.66),
                (14, fifth, 1, 0.59),
            ]
        else:
            plan = [
                (0, root, 2, 0.86),
                (3, fifth, 2, 0.68),
                (6, seventh, 1, 0.62),
                (7, top, 3, 0.83),
                (11, fifth, 1, 0.52),
                (12, root, 2, 0.74),
                (15, third, 1, 0.59),
            ]
        for tick, key, gate, vel in plan:
            touch = "finger"
            if bar in (2, 3) or vel < 0.57:
                touch = "mute"
            elif 4 <= bar < 8 or 18 <= bar < 24:
                touch = "pop" if key >= seventh and tick else "thumb"
            elif 12 <= bar < 16:
                touch = "pick"
            if take == "finger":
                touch = "finger"
            # Shift up the neck on the descending line, then return to first position.
            string = 4 if key < 33 else 3 if key < 40 else 2 if key < 46 else 1
            if bar in (8, 9, 10) and key >= 45:
                string = 1
            linked = bar in (8, 9, 10, 16, 17) and tick == 11
            note = Note(key, Fraction(gate * 25 - 5, 100), vel).param(string=string, technique=touch, legato=linked)
            if (bar, tick) in ((0, 7), (8, 0), (16, 0), (24, 0)):
                note = note.slide(-2.0, 0.067)
            notes.append((at(bar, tick), note))
    return place(notes, length=LENGTH)


def comp():
    notes = []

    def add(bar, tick, key, width, vel, lag=0):
        notes.append((at(bar, tick) + Fraction(lag, 1000), Note(key, Fraction(width, 100), vel)))

    for bar, symbol in enumerate(BARS):
        if bar in (0, 1, 12, 13):
            continue
        chord = CHANGES[symbol][-1]
        hits = [(2, 27), (9, 22), (14, 32)] if bar % 2 == 0 else [(3, 48), (9, 35)]
        if bar in (8, 9, 10, 16, 17):
            hits = [(0, 119), (10, 56)]
        if bar in (7, 11, 15, 19, 23):
            hits = [(0, 52), (6, 40), (12, 38)]
        if bar == 24:
            hits = [(0, 240)]
        for tick, width in hits:
            for j, key in enumerate(chord):
                add(bar, tick, key, width, 0.47 + 0.036 * j + (0.04 if tick == 0 else 0.0), 6 * j)
    # A short answering figure. It returns with the pickup displaced.
    for bar, melody in (
        (2, [(5, 76, 34), (7, 73, 49), (11, 71, 34), (13, 68, 35)]),
        (3, [(2, 66, 65), (8, 68, 39), (10, 71, 68)]),
        (8, [(2, 78, 61), (5, 76, 39), (7, 73, 90), (12, 69, 67)]),
        (9, [(0, 71, 75), (4, 73, 33), (6, 76, 93), (12, 73, 45)]),
        (10, [(0, 71, 53), (3, 68, 39), (5, 66, 90), (11, 64, 96)]),
        (11, [(0, 61, 57), (3, 64, 36), (5, 66, 125), (13, 70, 44)]),
        (16, [(1, 74, 100), (6, 78, 86), (11, 81, 91)]),
        (17, [(0, 79, 59), (3, 76, 51), (6, 73, 146), (14, 71, 43)]),
        (20, [(5, 78, 32), (7, 76, 44), (11, 73, 32), (13, 71, 47)]),
        (21, [(2, 68, 49), (6, 66, 37), (8, 71, 85)]),
        (22, [(0, 74, 93), (5, 71, 53), (9, 69, 89)]),
        (23, [(0, 68, 48), (3, 66, 48), (6, 64, 42), (9, 61, 40), (12, 70, 46)]),
    ):
        for j, (tick, key, width) in enumerate(melody):
            add(bar, tick, key, width, 0.75 - 0.048 * (j % 3))
    return place(notes, length=LENGTH)


def beat():
    notes = []

    def hit(bar, tick, sound, velocity, late=0, **params):
        item = Note(GM_DRUMS[sound], 0.0625, velocity).param(sound=sound, **params)
        notes.append((at(bar, tick) + Fraction(late, 1000), item))

    for bar in range(len(BARS)):
        if bar == 0:
            continue
        if bar == 24:
            hit(bar, 0, "kick", 0.85)
            hit(bar, 0, "crash", 0.58)
            hit(bar, 12, "kick", 0.74)
            hit(bar, 12, "pedal_hat", 0.66)
            continue
        if bar in (12, 13):
            hit(bar, 4, "pedal_hat", 0.47)
            hit(bar, 12, "rim", 0.53)
            continue
        hook = bar in (4, 8, 16, 18, 20)
        if hook:
            hit(bar, 0, "crash", 0.48)
        stop = bar in (7, 11, 15, 19, 23)
        kicks = (
            (0, 3, 6, 9)
            if stop
            else (0, 6, 11)
            if bar in (8, 9, 10, 16, 17)
            else (0, 7, 10)
            if bar % 2
            else (0, 3, 7, 11)
        )
        for k in kicks:
            hit(bar, k, "kick", 0.82 if not k else 0.71 if k != 11 else 0.57)
        for k in (4, 12):
            hit(bar, k, "rim" if 8 <= bar < 11 else "snare", 0.74 if k == 4 else 0.82, 17)
        if bar % 4 == 1:
            hit(bar, 9, "snare", 0.28, 7)
        if stop and bar != 23:
            hit(bar, 13, "snare", 0.39, 7)
            hit(bar, 14, "tom_hi", 0.58)
            hit(bar, 15, "tom_lo", 0.69)
        for k in range(0, 12 if stop else 16, 2):
            if k == 0 and hook:
                continue
            opener = k == 14 and bar % 2
            hit(
                bar,
                k,
                "open_hat" if opener else "hat",
                0.54 if k % 4 == 0 else 0.44,
                6,
                hat_openness=0.54 if opener else 0.12,
            )
    return place(notes, length=LENGTH)


def build(take, profile=None):
    if take not in ("band", "studio", "old", "finger", "bright", "fame", "warwick", "yamaha"):
        raise ValueError(take)
    model = {"old": BassGuitar.articulated, "bright": BassGuitar.roundwound}.get(take, BassGuitar.studio)
    ride = Fader(
        points=[
            (0, 0.0),
            (15, -0.6),
            (16, 0.25),
            (31, 0.2),
            (32, -0.7),
            (47, -0.4),
            (48, 1.3),
            (62, 0.5),
            (64, -0.6),
            (76, 0.45),
            (92, 0.6),
            (96, 0.2),
            (99, -1.0),
        ]
    )
    instrument = model()
    labels = {"band": "1", "fame": "1", "warwick": "2", "yamaha": "3"}
    if take in labels and (profile or take != "band"):
        if not profile:
            raise ValueError("Set NOTES_BASS_PROFILE to the JSON output of --fit-studio")
        controls = json.loads(Path(profile).read_text(encoding="utf-8"))
        instrument = BassGuitar.studio(bass_profile=controls["profiles"][labels[take]])
    music = Track("bass", instrument, gain=-1.9, fx=(ride,))(line(take))
    if take == "band":
        kit = RockKit(
            shell_model="studio",
            shell_overheads=0.61,
            shell_ambience=0.21,
            resonant_snare=True,
            wire_brightness=0.32,
            hat_model="plates",
            hat_color=0.24,
            cymbal_model="bronze",
        )
        piano = EPiano(tine=0.15, index=1.36, release=0.14)
        music = music | Track("kit", kit, gain=-0.65)(beat())
        music = music | Track(
            "keys",
            piano,
            gain=-6.1,
            pan=-0.12,
            fx=(
                Filter(cutoff=4900.0),
                Chorus(mix=0.18, depth=0.0014),
                Room(size=0.47, decay=0.72, damp=0.58, mix=0.14),
            ),
        )(comp())
    return Song(
        music,
        title="After Three",
        bpm=110,
        seed=851,
        sample_rate=44100,
        key="B minor",
        loudness=-22.5,
        tempo=[(0, 110), (16, 111), (32, 107), (48, 111), (64, 108), (72, 112), (92, 109), (96, 103)],
    )


song = build(os.environ.get("NOTES_AFTER", "band"), os.environ.get("NOTES_BASS_PROFILE"))
