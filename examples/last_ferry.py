"""Last Ferry. One theme passed from cello to violin to a driven electric guitar."""
import json
import os
from fractions import Fraction as Q
from pathlib import Path

from notes import Note, Song, cat, hit, place
from notes.ensemble import studio_ensemble

# Bass MIDI key, inner piano voicing, guitar frets from low E to high E.
HARMONY = {
    "d": (38, (53, 57, 64), "xx0231"),
    "B": (34, (53, 58, 62), "x13331"),
    "F": (29, (53, 57, 60), "133211"),
    "C": (36, (52, 55, 60), "x32010"),
    "g": (31, (50, 58, 62), "355333"),
    "A": (33, (52, 55, 61), "x02020"),
}
FORM = "dBFCdBgA" * 2 + "BFCdgBAA" + "dBgd"
THEME = [
    "57/5 60/1 62/5 60/1 57/3", "58/6 57/2 53/6",
    "53/3 55/1 57/4 60/6", "55/8 52/3 55/2",
    "57/5 60/1 62/4 65/4", "62/3 60/1 58/5 57/2 53/3",
    "55/4 58/3 60/1 62/6", "61/7 57/5",
]
SOLO = [
    "2:70/5,69/1,67/2 2:65/6", "2:65/3,67/1,69/5 1:72/5",
    "1:76/4,74/2,72/3 2:67/4", "2:69/5,72/1 1:74/7",
    "1:79/4,77/2,74/3 2:70/5", "2:70/3,72/1,74/4 1:77/6",
    "1:76/6,73/2 2:69/4,67/2", "2:64/3,67/1,69/4 1:73/6",
]


def build(profiles):
    events = {name: [] for name in ("piano", "violin", "cello", "acoustic", "electric", "bass", "drums")}
    pedal = []
    for i, symbol in enumerate(FORM):
        start = i*4
        root, chord, frets = HARMONY[symbol]
        power = [.46, .52, .57, .61, .68, .75, .48][i//4]
        if i < 8 or i >= 16:
            pedal.extend([(start+.08, .74), (start+3.83, 0.)])
            if i < 4 or i >= 24:
                events["piano"].append((start, Note(root+12, 3.25, power*.87)))
            for j, key in enumerate(chord):
                at = (.55, 1., 1.5)[j] if i < 4 else .012*j
                if i == 27 and j == 2:
                    key = 62
                events["piano"].append((start+at, Note(key, 3.35-at, power*(.83 if i < 8 or i >= 24 else .59))))
            if i in (1, 3, 7, 25):
                events["piano"].append((start+3.5, Note(chord[-1]+12, .38, power*.62)))
        if i < 16 or i >= 24:
            high = 8 <= i < 16
            name = "violin" if high else "cello"
            words = THEME[i%8] if i < 24 else ["57/5 60/1 62/6 57/2", "58/6 57/2 53/6", "55/4 58/4 57/6", "50/15"][i-24]
            notes = []
            for j, token in enumerate(words.split()):
                pitch, n = map(int, token.split("/"))
                nte = Note(pitch+12*high, Q(n, 4), power*(1.09 if j == 0 else .8 if n == 1 else 1.))
                if j == 2 and i in (0, 4, 8, 12, 24):
                    nte = nte.finger_change(transition=.16, dip_db=2.8)
                notes.append(nte)
            line = cat(notes).slur(f"line-{i}", transition=.025, dip_db=2.3)
            line = line.bow_dynamics([(0., -1.), (.4, 1.6), (.72, .45), (1., -3.2)])
            events[name].append((start, line))
        if 4 <= i < 24:
            strings = [(6-j, k+int(f)) for j, (k, f) in enumerate(zip((40, 45, 50, 55, 59, 64), frets, strict=True))
                       if f != "x"]
            if i < 16:
                for tick, choice in enumerate([0, -3, -2, -1, -3, -2, -1, -2]):
                    w, key = strings[choice]
                    nte = Note(key, .88, power*(.91 if tick == 0 else .66)).param(string=w)
                    events["acoustic"].append((start+Q(tick, 2), nte))
            else:
                for beat, order in [(0, strings), (1.5, strings[::-1][:3]), (2.5, strings)]:
                    for j, (w, key) in enumerate(order):
                        nte = Note(key, .91, power*(.73-.045*j)).param(string=w)
                        events["acoustic"].append((start+beat+j*.017, nte))
        if 16 <= i < 24:
            tick = 0
            for group in SOLO[i-16].split():
                wire, words = group.split(":")
                for j, token in enumerate(words.split(",")):
                    pitch, n = map(int, token.split("/"))
                    note = Note(pitch, Q(n, 4), power*(1.1 if not j else .94))
                    note = note.param(string=int(wire), legato=bool(j))
                    if n >= 4:
                        note = note.param(vibrato=.115, vibrato_rate=5.1, vibrato_delay=.29)
                    events["electric"].append((start+Q(tick, 4), note))
                    tick += n
        if 8 <= i < 24:
            wire = 3 if root >= 33 else 4
            for tick, key, width in [(0, root, 5), (6, root, 2), (8, root+7, 3), (12, root, 3)]:
                note = Note(key, Q(width, 4), power*(1.12 if tick == 0 else .94))
                note = note.param(string=wire, technique="mute" if tick == 6 else "finger")
                events["bass"].append((start+Q(tick, 4), note))
        if 7 <= i < 24:
            def drum(tick, name, strength, bar=start):
                events["drums"].append((bar+Q(tick, 4), hit(name, .12, strength)))
            if i != 7:
                for t in (0, 6, 8) if i < 16 else (0, 3, 6, 10):
                    drum(t, "kick", power*1.14)
                for t in (4, 12):
                    drum(t, "snare", power*1.12)
                for t in range(0, 14 if i in (15, 23) else 16, 2):
                    drum(t, "hat" if i < 16 else "ride", power*(.63 if t%4 == 0 else .41))
                if i in (8, 16, 20):
                    drum(0, "crash", .45)
            if i in (7, 15, 23):
                for t, sound in [(13, "tom_hi"), (14, "tom_mid"), (15, "tom_floor")]:
                    drum(t, sound, power*(t-8)/7.)
    tracks = studio_ensemble(pedal=pedal, **profiles)
    music = None
    for name, notes in events.items():
        part = tracks[name](place(notes, length=4*len(FORM)))
        music = part if music is None else music | part
    return Song(music, title="Last Ferry", key="D minor", bpm=94, seed=324, loudness=-20.,
                sample_rate=44100, tempo=[(0, 90), (16, 94), (32, 99), (64, 102), (92, 92), (96, 84), (108, 65)])


path = os.getenv("NOTES_ENSEMBLE")
song = build(json.loads(Path(path).read_text(encoding="utf-8")) if path else {})
