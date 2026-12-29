"""Blue Receipt. Muted bass theme with a slap answer and clipped electric piano."""

import json
import os
from fractions import Fraction as Q
from pathlib import Path

from notes import BassGuitar, EPiano, Note, RockKit, Room, Song, Track, hit, place

# Beat in sixteenths, string (1=G), fret, length, articulation.
HOOK = [(0, 2, 7, 8, "mute"), (9, 3, 7, 2, "finger"), (12, 2, 5, 2, "mute"), (15, 2, 7, 1, "mute")]
ANSWER = [(0, 1, 7, 6, "mute"), (7, 1, 5, 2, "mute"), (10, 2, 7, 3, "finger"), (14, 3, 7, 2, "mute")]
TURN = [(0, 3, 3, 5, "mute"), (6, 3, 7, 2, "finger"), (9, 2, 5, 3, "mute"), (13, 1, 5, 2, "finger")]
PUSH = [(0, 4, 0, 7, "mute"), (8, 3, 2, 2, "pick"), (10, 2, 6, 2, "pick"), (13, 2, 9, 2, "mute")]
LINES = [
    HOOK,
    ANSWER,
    TURN,
    PUSH,
    HOOK,
    ANSWER,
    TURN,
    [(0, 2, 2, 6, "mute"), (7, 2, 6, 2, "pick"), (11, 2, 9, 3, "pick")],
    [(0, 4, 5, 2, "thumb"), (3, 2, 7, 2, "pop"), (6, 4, 5, 2, "thumb"), (9, 3, 7, 2, "thumb"), (12, 1, 5, 3, "pop")],
    [(0, 3, 5, 2, "thumb"), (3, 1, 7, 3, "pop"), (7, 3, 5, 2, "thumb"), (10, 2, 3, 2, "mute"), (12, 2, 7, 3, "pop")],
    [(0, 3, 3, 4, "pick"), (5, 2, 2, 2, "pick"), (8, 2, 5, 3, "pick"), (12, 1, 4, 3, "mute")],
    [(0, 2, 2, 6, "mute"), (7, 3, 2, 2, "finger"), (10, 2, 6, 2, "mute")],
    HOOK,
    ANSWER,
    [(0, 2, 5, 5, "mute"), (6, 2, 2, 2, "finger"), (8, 3, 2, 2, "finger"), (11, 4, 4, 3, "mute")],
    [(0, 4, 5, 3, "thumb"), (4, 2, 7, 10, "mute")],
]
END = len(LINES) * 4
HARMONY = [(55, 60, 64, 71), (53, 60, 64, 69), (52, 59, 62, 67), (56, 62, 65, 71)]


def beat(bar, t):
    return 4 * bar + Q(t, 4) + (Q(1, 32) if t % 2 else 0)


def bass():
    line = []
    for bar, notes in enumerate(LINES):
        for t, wire, fret, n, mode in notes:
            key = (43, 38, 33, 28)[wire - 1] + fret
            length = Q(n, 4) - Q(1, 24)
            v = 0.82 if t == 0 else 0.76 if t in (4, 8, 12) else 0.63
            if mode == "pop":
                v *= 0.84
            note = Note(key, length, v).param(string=wire, technique=mode)
            line.append((beat(bar, t), note))
    return place(line, length=END)


def rhythm():
    drums = []
    keys = []
    for i in range(2, 16):

        def add(t, s, v, bar=i, **kw):
            drums.append((beat(bar, t), hit(s, 0.12, v).param(**kw)))

        if i in (4, 8, 12, 15):
            add(0, "crash", 0.51)
        add(0, "kick", 0.88)
        if i == 15:
            add(4, "kick", 0.82)
            add(4, "snare", 0.85)
            add(4, "tom_floor", 0.77)
        else:
            for t in (6, 10) if i % 2 else (7, 10, 14):
                if i not in (7, 11, 14) or t < 9:
                    add(t, "kick", 0.72)
            add(4, "snare", 0.78, hit_position=0.16)
            if i not in (7, 11, 14):
                add(12, "snare", 0.84, rimshot=0.28)
            else:
                add(10, "tom_hi", 0.66)
                add(12, "tom_mid", 0.7)
                add(14, "tom_floor", 0.76)
            for t in range(0, 16, 2):
                if (i in (4, 8, 12) and t == 0) or (i in (7, 11, 14) and t >= 10):
                    continue
                add(t, "hat", 0.46 if t % 4 == 0 else 0.32, hat_openness=0.31 if t == 14 else 0.11)
        if i < 4:
            continue
        chord = HARMONY[i % 4] if i < 14 else HARMONY[3 if i == 14 else 0]
        for t in [4] if i == 15 else [3, 9] if i % 2 else [2, 7, 12]:
            for j, key in enumerate(chord):
                v = (0.56 if t < 6 else 0.49) * (1.0 - 0.04 * j)
                keys.append((beat(i, t) + Q(j, 120), Note(key, 2.1 if i == 15 else 0.31 if t == 7 else 0.47, v)))
    kit = RockKit.acoustic(kick_rebound=0.5, floor_contact=1.0, shell_overheads=0.48, shell_ambience=0.16)
    piano = EPiano(tine=0.15, index=1.36, release=0.14)
    return Track("kit", kit, gain=-1.25)(place(drums, length=END)) | Track(
        "keys", piano, gain=-7.4, pan=0.15, fx=(Room(decay=0.75, mix=0.095),)
    )(place(keys, length=END))


def build(version, stiffness=(), attack=0., losses=()):
    if version not in ("old", "new", "old-bass", "new-bass"):
        raise ValueError("invalid NOTES_RECEIPT")
    inst = BassGuitar.studio(strike_model="travel", palm_response=float(version.startswith("new")),
                            open_stiffness=stiffness, palm_attack=attack, fret_losses=losses)
    music = Track("bass", inst, gain=-1.55)(bass())
    if not version.endswith("-bass"):
        music = music | rhythm()
    return Song(
        music,
        title="Blue Receipt",
        key="A minor",
        seed=482,
        bpm=102,
        sample_rate=44100,
        loudness=-23.0,
        tempo=[(0, 100), (8, 104), (16, 107), (32, 111), (44, 104), (48, 107), (56, 101), (60, 90)],
    )


profile = os.getenv("NOTES_BASS_PROFILE")
loss_path = os.getenv("NOTES_BASS_LOSSES")
song = build(os.getenv("NOTES_RECEIPT", "new"),
             json.loads(Path(profile).read_text(encoding="utf-8"))["open_stiffness"] if profile else (),
             float(os.getenv("NOTES_BASS_ATTACK", "0")),
             json.loads(Path(loss_path).read_text(encoding="utf-8")) if loss_path else ())
