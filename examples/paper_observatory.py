"""Paper Observatory. A minor waltz that opens out into B flat major."""

import json
import os
from dataclasses import replace
from pathlib import Path

from notes import Cello, Note, Piano, Room, Song, Track, Violin, cat, place

VOICES = {
    "g": (43, 50, 58, 62, 69),
    "e": (39, 46, 55, 62, 67),
    "b": (34, 41, 53, 62, 65),
    "f": (41, 48, 57, 60, 65),
    "c": (36, 43, 51, 58, 63),
    "d": (38, 45, 54, 60, 69),
    "a": (33, 40, 52, 61, 67),
    "s": (38, 45, 55, 58, 62),
    "j": (43, 50, 59, 62, 67),
    "u": (38, 45, 53, 60, 65),
    "h": (41, 48, 55, 58, 63),
}
CHANGES = "gebf cgds gebf cgdd beuh ecdd gebf geds"
CHANGES = CHANGES.replace(" ", "")
END = 96
AIR = Room(size=0.68, decay=1.64, mix=0.155, damp=0.58)
THEME = ["74:3 79:1 81:2", "82:3 81:1 79:2", "77:2 74:3 72:1", "69:5"]
ANSWER = ["75:3 74:1 72:2", "70:2 74:2 79:2", "78:3 76:1 74:2", "79:5"]


# Each number after a colon is an eighth-note count.
def parse(bar):
    return [tuple(map(int, item.split(":"))) for item in bar.split()]


def keyboard():
    events = []
    pedal = []
    for i, name in enumerate(CHANGES):
        root, fifth, lo, mid, top = VOICES[name]
        power = [
            0.44,
            0.40,
            0.45,
            0.37,
            0.45,
            0.51,
            0.49,
            0.33,
            0.41,
            0.42,
            0.48,
            0.43,
            0.48,
            0.52,
            0.56,
            0.45,
            0.52,
            0.47,
            0.54,
            0.51,
            0.57,
            0.60,
            0.63,
            0.39,
            0.61,
            0.58,
            0.64,
            0.59,
            0.54,
            0.43,
            0.36,
            0.33,
        ][i]
        t = 3 * i

        def put(at, key, length, strength, start=t, v=power):
            events.append((start + at, Note(key, min(2.985 - at, length), v * strength)))

        pedal.extend([(t + 0.055, 0.65 if i < 16 else 0.75), (t + 2.86, 0.0)])
        put(0.016, root, 2.63, 1.14)
        if i in (7, 15, 23, 31):
            for j, k in enumerate([fifth, lo, mid]):
                put(0.19 + j * 0.18, k, 2.1, 0.84 - j * 0.055)
        elif 16 <= i < 28:
            for j, key in enumerate((fifth, lo, mid, top, mid)):
                put(0.5 * (j + 1) + 0.012, key, 0.79, [0.68, 0.93, 0.75, 0.9, 0.61][j])
        else:
            put(0.52, fifth, 1.52, 0.68)
            put(1.02, lo, 1.17, 0.82)
            put(1.053, mid, 0.91, 0.73)
            put(2.04, top if i >= 8 else mid, 0.64, 0.65)
        if i < 8 or i >= 28:
            line = (
                (THEME + ANSWER)[i] if i < 8 else ["86:3 91:1 93:2", "94:3 93:1 91:2", "90:2 86:2 81:2", "79:6"][i - 28]
            )
            at = 0
            for key, count in parse(line):
                events.append(
                    (t + at, Note(key, count * 0.5 - 0.045, (0.54 if i < 8 else 0.38) * (0.84 if count == 1 else 1.0)))
                )
                at += count / 2
        if i in (9, 13, 17, 21):
            put(2.02, top + 12, 0.40, 0.75)
            put(2.54, mid + 12, 0.36, 0.65)
    model = Piano.grand(
        register_model="balanced",
        stretch_tuning=1.0,
        touch_voicing=1.0,
        unison_motion=1.0,
        key_return=1.0,
        damper_model="graded",
        hammer_reset=0.5,
        restrike=1.0,
        repetition_damping=1.0,
        fundamental_loss=(2.907323, -2.30848),
    )
    return Track("grand", model, gain=14.1, pan=0.05, sustain_pedal=pedal, fx=(AIR,))(place(events, length=END))


def phrase(start, lines, power, shift=0, end=None):
    notes = []
    for j, line in enumerate(lines):
        for m, (key, width) in enumerate(parse(line)):
            n = Note(key + shift, width / 2, power * (0.84 if width == 1 else 0.94 if m else 1.0))
            if j and not m:
                n = n.rebow(brake=0.056, recovery=0.076, residual_db=-13.0)
            notes.append(n)
    line = cat(notes)
    if len(notes) > 1:
        line = line.slur(f"flight-{start}-{shift}", transition=0.027, dip_db=2.1, dip_time=0.068)
    line = line.bow_dynamics([(0.0, -1.6), (0.27, 0.5), (0.57, 1.8), (0.79, 0.3), (1.0, -2.9)])
    if end:
        line = line.param(bow_end=end)
    return 3 * start, line


def strings(profile=None, *, violin_only=False):
    low = [
        phrase(6, ["50:6", "55:5"], 0.38, end="lift"),
        phrase(8, THEME[:2], 0.56, -24, "lift"),
        phrase(10, THEME[2:], 0.49, -24, "stop"),
        phrase(12, ANSWER[:2], 0.59, -24, "lift"),
        phrase(14, ["78:3 81:1 84:2", "81:3 78:2"], 0.59, -24, "stop"),
        phrase(16, ["50:4 53:2", "55:4"], 0.42, end="lift"),
        phrase(18, ["53:6", "51:3 48:2"], 0.43, end="lift"),
        phrase(20, ["46:4 50:2", "51:5"], 0.47, end="lift"),
        phrase(22, ["54:3 57:3", "60:2 57:2"], 0.52, end="stop"),
        phrase(24, ["58:3 62:3", "63:3 62:1 58:2"], 0.53, end="lift"),
        phrase(26, ["62:2 58:3 53:1", "57:4"], 0.53, end="lift"),
        phrase(28, ["55:6", "51:4 55:2"], 0.44, end="lift"),
        phrase(30, ["50:6", "43:5"], 0.39, end="ring"),
    ]
    high = [
        phrase(14, ["69:4 72:2", "74:4"], 0.36),
        phrase(16, ["77:3 82:1 84:2", "86:3 84:1 82:2"], 0.56),
        phrase(18, ["81:2 77:3 74:1", "75:3 77:2"], 0.51),
        phrase(20, ["79:2 82:2 86:2", "87:3 86:1 84:2"], 0.65),
        phrase(22, ["81:3 78:1 74:2", "69:3"], 0.5),
        phrase(24, ["86:3 91:1 93:2", "94:3 93:1 91:2"], 0.73),
        phrase(26, ["89:2 86:3 84:1", "81:4 77:1"], 0.63),
        phrase(28, ["74:6", "75:4 74:2"], 0.45),
        phrase(30, ["69:4 66:2", "67:4"], 0.35),
    ]
    cell = Cello.arco(
        relative_strings=True,
        cello_string="auto",
        position_colour=1.0,
        register_balance=0.66,
        vibrato=0.103,
        vibrato_rate=4.83,
        release=0.18,
    )
    violin = Violin.concert(
        bow_capture=1.0,
        soft_entry=1.0,
        bow_texture=0.83,
        vibrato=0.115,
        vibrato_profile=((0.0, 0.1, 0.9), (0.32, 0.97, 1.0), (0.74, 1.1, 1.03), (1.0, 0.51, 0.94)),
        release=0.39,
    )
    if profile:
        cell = replace(cell, **profile["cello"])
        violin = replace(violin, **profile["violin"])
    top = Track("violin", violin, gain=-8.0, pan=-0.21, fx=(AIR,))(place(high, length=END))
    if violin_only:
        return top
    return Track("cello", cell, gain=-6.4, pan=0.23, fx=(AIR,))(place(low, length=END)) | top


path = os.getenv("NOTES_OBSERVATORY_STRINGS")
solo = os.getenv("NOTES_OBSERVATORY_VIOLIN_ONLY") == "1"
parts = strings(json.loads(Path(path).read_text(encoding="utf-8")) if path else None, violin_only=solo)
song = Song(
    parts if solo else keyboard() | parts,
    title="Paper Observatory",
    meter="3/4",
    key="G minor",
    seed=342,
    bpm=80,
    sample_rate=44100,
    loudness=-21.0,
    tempo=[
        (0, 77),
        (6, 82),
        (15, 76),
        (21, 66),
        (24, 80),
        (36, 84),
        (45, 73),
        (48, 86),
        (60, 90),
        (69, 68),
        (72, 84),
        (78, 80),
        (84, 72),
        (90, 63),
        (93, 49),
    ],
)
