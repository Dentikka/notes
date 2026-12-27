"""Red Dial. Original electric trio in E minor.

NOTES_DIAL=band, fixed, hand, span, previous or clean. The four isolated
versions share the same MIDI and every non-muted note onset. Short
controller gates and the intended lengths under the palm are written
separately. No recording or recorded impulse response is needed.
"""

from __future__ import annotations

import os
from fractions import Fraction

from notes import BassGuitar, Cabinet, Fader, Note, PedalDrive, RockKit, Room, SingleCoilGuitar, Song, Track, place
from notes.engine.coil import OPEN
from notes.ir import GM_DRUMS

# Each bar contains sixteen subdivisions. A dot is silence, m is a
# muted pulse, s a slide into the note, h a hammer or pull, b a bend.
# The falling answer from B to G returns in three registers.
CALL = "40m:2 40m:1 47:3 45:2 43:2 40m:2 43:2 45:2"
REPLY = "47:3 50:1 52s:4 50:2 47:2 45:2 43:2"
UP = "52m:2 52m:1 59:3 57:2 55:2 52m:2 55:2 57:2"
HIGH = "64:2 67:1 71:3 69:2 67:2 64:2 67:2 69:2"
BARS = [
    CALL,
    REPLY,
    "40m:2 40m:1 47:3 45:2 43:3 45h:1 47:2 50:2",
    "52s:4 55:2 52:2 50:2 47:2 .:2 43:2",
    CALL,
    "48:3 50:1 52:4 55:2 52:2 50:2 48:2",
    "45m:2 45m:1 52:3 50:2 48:2 45m:2 48:2 50:2",
    "47:2 51:2 54:2 57:2 59:4 .:4",
    UP,
    "60:3 62:1 64s:4 67:2 64:2 62:2 60:2",
    "62:2 64h:1 66:3 64:2 62:2 57:2 59:2 62:2",
    "64:8 .:4 59:2 62:2",
    "64s:5 67:1 69:2 69b:8",
    "72:3 71h:1 67:3 64:1 62:2 64h:2 67:2 64:2",
    "62:2 60:2 57:3 59h:1 60:2 62:2 64:2 67:2",
    "66:3 64:1 63:2 59:2 57:3 54:1 51:2 .:2",
    "40m:2 40m:1 47:3 .:2 43:2 40m:2 .:4",
    "40m:2 40m:1 47:3 45:2 43:2 40m:2 43:1 45h:1 47:2",
    UP,
    "59:3 62:1 64:2 67:2 69:2 71:2 74:2 76:2",
    HIGH,
    "72:3 74:1 76:4 79:2 76:2 74:2 72:2",
    "69b:6 67:2 64:2 62:2 60:2 57:2",
    "59:2 63:2 66:2 69:2 71:2 69:1 67:1 66:2 63:2",
    "64:6 .:2 40m:2 .:2 40:4",
]
ROOTS = (28, 28, 28, 28, 28, 36, 33, 35, 28, 36, 38, 28, 28, 36, 33, 35, 28, 28, 28, 31, 28, 36, 33, 35, 28)
TEMPO = [
    (0, 116),
    (16, 119),
    (32, 121),
    (44, 116),
    (48, 112),
    (60, 114),
    (64, 110),
    (68, 116),
    (72, 121),
    (80, 124),
    (92, 119),
    (96, 106),
    (99, 89),
]
LENGTH = 4 * len(BARS)


def at(bar, tick):
    return 4 * bar + Fraction(str(tick)) / 4


def guitar(use_span):
    notes = []
    for bar, phrase in enumerate(BARS):
        tick = 0
        for item in phrase.split():
            code, duration = item.split(":")
            width = int(duration)
            if code != ".":
                pitch = int(code.rstrip("mshb"))
                wire = next(i for i, low in enumerate((73, 66, 59, 53, 47, 40), 1) if pitch >= low)
                if (bar, tick) in ((12, 8), (22, 0)):
                    wire = 2
                assert 0 <= pitch - OPEN[wire - 1] <= 17
                accent = 0.85 if tick in (0, 3, 8) else 0.79 if tick % 4 == 0 else 0.7
                accent *= 0.87 if bar in (0, 1, 16) else 1.06 if bar >= 19 else 1.0
                muted = code.endswith("m")
                params = dict(string=wire, pick_hardness=0.54 if muted else 0.59)
                gate = width / 4.0 - (0.070 if width >= 2 else 0.036)
                if muted:
                    # Mimic a short MIDI pickup trigger, even for an accented thump.
                    gate = 0.105
                    params.update(palm_mute=True, source_gain_db=-8.0, damp_strings=(5, 6))
                    if use_span:
                        params["palm_span"] = 0.083 if width == 1 else (0.212 if tick == 0 else 0.164)
                else:
                    params["source_gain_db"] = 1.2 if bar >= 12 else -0.9
                    if code.endswith("s"):
                        params.update(slide=-2.0, slide_time=0.062)
                    if code.endswith("h"):
                        params.update(legato=True, source_gain_db=3.1)
                    if code.endswith("b"):
                        params.update(bend=2.0, bend_start=0.067, bend_time=0.27, vibrato=0.107, vibrato_delay=0.395)
                    elif width >= 4:
                        params.update(vibrato=0.084, vibrato_delay=0.22)
                    if bar == 24 and tick == 12:
                        gate = 0.99
                        params.update(damp_strings=(5, 6), pick_hardness=0.34)
                notes.append((at(bar, tick), Note(pitch, Fraction(str(round(gate, 4))), accent).param(**params)))
            tick += width
        assert tick == 16
    return place(notes, length=LENGTH)


def rhythm():
    bass = []
    drums = []

    def tap(bar, t, key, level, **kw):
        drums.append((at(bar, t), Note(GM_DRUMS[key], 0.115, level).param(sound=key, **kw)))

    for j, root in enumerate(ROOTS):
        if j == 0:
            continue
        if j == 1:
            for t, level in [(8, 0.45), (10, 0.56), (12, 0.62), (14, 0.74)]:
                tap(j, t, "tom_floor", level)
            continue
        if j == 24:
            for t in (0, 8, 12):
                tap(j, t, "kick", 0.84)
                tap(j, t, "tom_floor", 0.72)
                bass.append((at(j, t), Note(28, 0.40 if t == 8 else 0.92, 0.82)))
            tap(j, 0, "crash", 0.49)
            break
        fill = j in (3, 7, 11, 15, 19, 23)
        spare = j in (12, 13, 14, 15)
        if j == 16:
            line = [(0, root, 3, 0.78), (3, root + 7, 2, 0.63), (8, root + 3, 2, 0.72), (10, root, 2, 0.69)]
        elif spare:
            line = [(0, root, 6, 0.76), (6, root + 7, 4, 0.65), (11, root + 12, 3, 0.62)]
        elif fill:
            line = [(0, root, 4, 0.8), (6, root + 7, 2, 0.63), (8, root, 4, 0.75)]
        else:
            line = [
                (0, root, 2, 0.76),
                (3, root + 7, 3, 0.69),
                (6, root + 12, 2, 0.6),
                (8, root, 2, 0.73),
                (11, root, 2, 0.62),
                (14, ROOTS[j + 1] + (1 if root >= ROOTS[j + 1] else -1), 2, 0.59),
            ]
        for t, p, w, v in line:
            bass.append(
                (at(j, t), Note(p, (w - 0.32) / 4.0, v).param(technique="mute" if t == 11 and not spare else "finger"))
            )
        if j in (2, 4, 8, 12, 18, 20):
            tap(j, 0, "crash", 0.5 if j < 18 else 0.61)
        kicks = (0, 8) if fill else (0, 6, 11) if spare else (0, 3, 8, 10) if j == 16 else (0, 3, 8, 11)
        for t in kicks:
            tap(j, t, "kick", 0.83 if t % 8 == 0 else 0.69)
        for t in (8,) if spare else (4,) if fill or j == 16 else (4, 12):
            tap(j, t + 0.048, "snare", 0.79 if j >= 18 else 0.71)
        if j == 16:
            continue
        for t in range(0, 12 if fill else 16, 2):
            vel = (0.49, 0.31, 0.40, 0.34)[t // 2 % 4]
            if j in (2, 4, 8, 12, 18, 20) and not t:
                continue
            if spare or 20 <= j < 24:
                tap(j, t, "ride", vel * 0.92, ride_position=0.69)
            else:
                tap(j, t, "hat", vel, hat_openness=0.43 if t == 14 and j % 2 else 0.12)
        if fill:
            for t, sound in enumerate(("snare", "tom_hi", "tom_lo", "tom_floor"), 12):
                tap(j, t, sound, 0.55 + 0.082 * (t - 12))
        elif j % 2:
            tap(j, 7.05, "snare", 0.26)
    return place(bass, length=LENGTH), place(drums, length=LENGTH)


def rides():
    # The long contour is shared. The guitar steps back under the kit
    # at the break, with a second upward sweep into the final answer.
    arc = [
        (0, -4.8),
        (3, -3.3),
        (4, -4.0),
        (7.7, -1.7),
        (8, 0.0),
        (14, 0.8),
        (15.8, -1.7),
        (16, -0.6),
        (21, -0.1),
        (26, 1.0),
        (30, 1.3),
        (31.85, -1.6),
        (32, 0.25),
        (38, 0.35),
        (42, 1.55),
        (45, 0.5),
        (47, -2.4),
        (48, -2.2),
        (51, -0.55),
        (55, -1.4),
        (60, 1.25),
        (62.9, 0.7),
        (63.98, -4.2),
        (64, -4.5),
        (67.7, -3.6),
        (68, -2.0),
        (71.8, 0.0),
        (72, 0.2),
        (77, 1.0),
        (80, 1.55),
        (86, 1.8),
        (89, 0.55),
        (92, 1.3),
        (95.2, 2.1),
        (96, 1.4),
        (97.7, -2.1),
        (98, -0.3),
        (99, 1.8),
        (100, -0.4),
        (102, -16.0),
    ]
    guitar = [
        (0, 1.4),
        (7.8, 1.2),
        (8, 0.0),
        (16, -0.3),
        (32, 0.6),
        (46, 0.3),
        (48, 1.2),
        (59, 0.8),
        (63.8, -0.4),
        (64, -1.6),
        (68, 0.2),
        (74, 0.4),
        (95, -0.15),
        (99, 0.45),
    ]
    return Fader(points=arc), Fader(points=guitar)


def build(mode):
    if mode not in ("band", "fixed", "hand", "span", "previous", "clean"):
        raise ValueError("unknown NOTES_DIAL take")
    move = mode not in ("previous", "span")
    source = SingleCoilGuitar.nickel_neck(
        amplified=False, palm_timing="gate", pick_return=float(move), sympathetic=0.25
    )
    fx = (Cabinet(model="practice", room=0.0),)
    if mode != "clean":
        fx = (PedalDrive.rodent(0.46, 0.71), *fx)
    full = mode in ("band", "fixed")
    live = mode == "band"
    arc, focus = rides()
    if full:
        if live:
            fx += (focus, arc)
        fx += (Room(size=0.47, decay=0.59, damp=0.59, mix=0.135),)
    music = Track("guitar", source, gain=-3.6 if live else 0.0, fx=fx)(guitar(mode != "previous"))
    if full:
        low, beat = rhythm()
        kit = RockKit(
            shell_model="studio",
            shell_overheads=0.49,
            shell_ambience=0.17,
            resonant_snare=True,
            wire_brightness=0.36,
            rimshot=0.15,
            hat_model="plates",
            hat_color=0.29,
            cymbal_model="bronze",
        )
        bus = (arc,) if live else ()
        music = music | Track("bass", BassGuitar.articulated(tone=0.59), gain=-4.4 if live else -5.0, fx=bus)(low)
        music = music | Track("kit", kit, gain=-1.0 if live else -2.5, fx=bus)(beat)
    return Song(
        music,
        title="Red Dial",
        bpm=116,
        tempo=TEMPO,
        key="E minor",
        meter="4/4",
        sample_rate=44100,
        seed=823,
        loudness=-21.0,
    )


song = build(os.environ.get("NOTES_DIAL", "band"))
