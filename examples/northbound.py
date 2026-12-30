"""Northbound. A twelve-bar guitar miniature in F-sharp minor."""
import json
import os
from fractions import Fraction as Q
from pathlib import Path

from notes import BassGuitar, FingerHand, Note, RockKit, Room, Song, Track, hit, place, rock_guitar

# Duration in eighth notes. Endings leave a breath before the theme returns.
LINES = [
    "54/2 61/1 64/1 66/4",
    "69/3 68/1 66/2 64/1 -/1",
    "61/2 64/1 66/1 69/3 73/1",
    "71/4 68/2 64/1 -/1",
    "66/2 73/1 76/1 78/4",
    "81/3 80/1 78/2 76/1 73/1",
    "74/3 73/1 69/2 66/2",
    "68/5 66/1 65/1 -/1",
    "66/2 73/1 76/1 78/4",
    "81/2 80/1 78/1 76/2 73/2",
    "71/2 69/1 68/1 66/2 65/2",
    "66/8",
]
ROOTS = [30, 38, 33, 28, 30, 33, 38, 37, 30, 38, 28, 30]


def build():
    lead, answer, bass, drums = [], [], [], []
    sides = [[], []]
    for i, (line, root) in enumerate(zip(LINES, ROOTS, strict=True)):
        start = 4*i
        level = [.58, .62, .68, .64, .83, .87, .78, .64, .91, .87, .78, .65][i]
        tick = 0
        for word in line.split():
            pitch, width = word.split("/")
            width = int(width)
            if pitch != "-":
                power = level*(1. if tick in (0, 4) else .87)
                lead.append((start+Q(tick, 2), Note(int(pitch), Q(width, 2), power)))
            tick += width
        assert tick == 8
        if i >= 8:
            for j, k in enumerate(((61, 69), (74, 69), (68, 61), (61,))[i-8]):
                answer.append((start+2*j, Note(k, 4 if i == 11 else 2, level*.79)))
        if i < 2:
            continue
        hits = [(0, 8)] if i == 11 else [(0, 3), (3, 1), (4, 3), (7, 1)]
        if i in (3, 7):
            hits = [(0, 4), (4, 1), (5, 1)]
        for t, n in hits:
            bass.append((start+t/2, Note(root, n/2-.05, level*.98).param(technique="pick")))
            for side, part in enumerate(sides):
                for j, key in enumerate([root+12, root+19] if n > 1 else [root+12]):
                    at = start+t/2+side*.027+j*.018
                    part.append((at, Note(key, n/2-.07, level*(.93-.16*j)).param(palm_mute=n == 1)))
            if t != 7:
                drums.append((start+t/2, hit("kick", .13, level)))
        if i in (4, 8, 11):
            drums.append((start, hit("crash", .4, .55)))
        if i == 11:
            continue
        for t in (1, 3):
            drums.append((start+t, hit("snare", .16, level)))
        for j in range(8):
            drums.append((start+j/2, hit("ride" if i >= 8 else "hat", .12, .31 if j % 2 else .48)))
        if i in (3, 7):
            for j, sound in enumerate(("tom_hi", "tom_mid", "tom_floor")):
                drums.append((start+3.25+j*.25, hit(sound, .15, .55+.08*j)))
    finger = float(os.getenv("NOTES_FINGER_VIBRATO", "0"))
    profile = os.getenv("NOTES_FINGER_HAND")
    if profile:
        finger = FingerHand.from_dict(json.loads(Path(profile).read_text(encoding="utf-8")))
    parts = rock_guitar("lead", output_db=-1., finger=finger)(place(lead, length=48))
    parts |= rock_guitar("answer", "harmony", pan=.37, output_db=-2.)(place(answer, length=48))
    for role, part in zip(("left", "right"), sides, strict=True):
        parts |= rock_guitar(role, role)(place(part, length=48))
    parts |= Track("bass", BassGuitar.studio(strike_model="travel"), gain=-1.)(place(bass, length=48))
    parts |= Track("kit", RockKit.acoustic(kick_rebound=.5, shell_overheads=.45), gain=.3,
                   fx=(Room(decay=.78, mix=.06),))(place(drums, length=48))
    return Song(parts, bpm=101, tempo=[(0, 101), (8, 105), (32, 108), (44, 87)],
                key="F# minor", seed=188, title="Northbound", sample_rate=44100, loudness=-19.)


song = build()
