"""Salt Lanterns. A chamber rock ballad in compound time."""
import json
import os
from dataclasses import replace
from fractions import Fraction as Q
from pathlib import Path

from notes import Fader, Note, Song, cat, hit, place
from notes.ensemble import studio_ensemble

# Bass, open guitar shape, inner keyboard voices.
CHORDS = {
    "e": (28, "022000", (52, 55, 59)),
    "C": (36, "x32010", (52, 55, 60)),
    "G": (31, "320003", (50, 55, 59)),
    "D": (38, "xx0232", (54, 57, 62)),
    "a": (33, "x02210", (52, 57, 60)),
    "B": (35, "x21202", (51, 57, 59)),
}
FORM = "eCGD" "eCGDeCaB" "GDeCGBCD" "aeCB" "eCGDeCaB" "CDee"
TEMPO = [(0, 76), (9, 72), (12, 82), (27, 86), (36, 90), (57, 84),
         (60, 78), (69, 84), (72, 92), (90, 87), (96, 76), (102, 68), (105, 52)]
# MIDI pitches and sixteenth counts. Underscores leave room for the next phrase.
HOOK = ["59/2 64/5 62/1 59/4", "60/6 55/3 52/2 _/1", "50/2 55/5 59/1 62/4", "57/7 54/3 _/2"]
VERSE = HOOK + ["59/2 64/4 67/3 64/3", "62/2 60/6 55/4", "57/5 60/1 59/2 57/4", "54/4 51/2 47/5 _/1"]
CHORUS = ["71/2 74/5 79/1 78/2 74/2", "76/2 74/5 69/3 _/2", "71/2 76/5 79/1 83/4",
          "81/2 79/6 76/3 _/1", "74/3 71/3 67/4 69/2", "71/6 75/3 78/3",
          "79/5 76/1 72/3 71/3", "69/5 66/3 62/3 _/1"]
SOLO = ["2:71/2,76/5,74/1 2:71/4", "2:72/4,71/2 3:67/3 2:64/2 -:0/1",
        "3:62/2,67/4 2:71/2 1:74/3,76/1", "1:78/6,76/1,74/2 2:69/2 -:0/1",
        "2:71/2 1:76/4,79/2,83/4", "1:84/3,83/1,79/4,76/4",
        "1:81/3,79/1,76/2 2:72/3,71/1,69/2", "2:71/3,75/3 1:78/5 -:0/1"]
POWER = [.45,.48,.54,.42, .53,.58,.61,.52,.62,.65,.69,.59, .66,.69,.76,.62,.71,.75,.8,.58,
         .44,.47,.56,.63, .73,.69,.75,.72,.81,.8,.76,.64, .54,.49,.43,.34]


def build(profiles):
    pedal = [(3*i+t, level) for i in (*range(4), *range(12, 20), *range(32, 36))
             for t, level in ((.04, .76), (2.91, 0.))]
    tracks = studio_ensemble(pedal=pedal, **profiles)
    acoustic = tracks["acoustic"]
    # Bring the exposed arpeggio forward, then make room for the first downstroke.
    ride = Fader(points=[(59, 0.), (60, 3.8), (66, 4.2), (71, 5.), (72, 0.)])
    tracks["acoustic"] = replace(acoustic, fx=(*acoustic.fx, ride))
    if "electric_fader" not in profiles:
        lead = tracks["electric"]
        tracks["electric"] = replace(lead, fx=(*lead.fx, Fader(points=[(0, -5.)])))
    parts = {k: [] for k in tracks}
    for i, symbol in enumerate(FORM):
        root, shape, keys = CHORDS[symbol]
        power = POWER[i]
        start = i*3

        def add(name, tick, event, origin=start):
            parts[name].append((origin+Q(tick, 4), event))

        if i < 4 or 12 <= i < 20 or i >= 32:
            amp = power*(.64 if 12 <= i < 20 else .9)
            add("piano", 0, Note(root+12, 2.6, amp))
            for j, k in enumerate(keys):
                parts["piano"].append((start+.016*j+.015, Note(k, 2.49, amp*.75)))
            if i < 4 or i >= 32:
                words = HOOK[i] if i < 4 else ["60/2 64/5 62/1 60/4", "57/6 54/5 _/1",
                                              "59/2 64/5 62/1 59/4", "52/12"][i-32]
                tick = 0
                for token in words.split():
                    key, n = token.split("/")
                    if key != "_":
                        add("piano", tick, Note(int(key)+12, int(n)/4-.04, power*(1.12 if tick == 2 else .96)))
                    tick += int(n)
        if 4 <= i < 20 or 32 <= i < 35:
            name = "violin" if 12 <= i < 20 else "cello"
            words = (VERSE+CHORUS)[i-4] if i < 20 else ["52/5 55/1 60/6", "57/6 54/4 _/2", "52/12"][i-32]
            notes = []
            for token in words.split():
                key, n = token.split("/")
                if key != "_":
                    notes.append(Note(int(key), Q(int(n), 4), power*(.82 if n == "1" else 1.)))
            line = cat(notes).slur(f"tide-{i}", transition=.035, dip_db=1.6)
            add(name, 0, line.bow_dynamics([(0., -1.), (.35, 1.8), (.74, .3), (1., -2.7)]))
        if 4 <= i < 12 or 20 <= i < 32:
            strings = [(6-j, p+int(f)) for j, (p, f) in enumerate(zip((40,45,50,55,59,64), shape, strict=True))
                       if f != "x"]
            if i < 24:
                pattern = [0,-3,-2,-1,-2,-3] if i%2 == 0 else [0,-2,-1,-3,-2,-1]
                for j, index in enumerate(pattern):
                    w, k = strings[index]
                    gain = (1.14 if i >= 20 else .81)*power*(1. if j in (0, 3) else .74)
                    add("acoustic", 2*j, Note(k, .97, gain).param(string=w))
            else:
                for t, order in [(0, strings), (6, strings[-3:]), (10, strings[::-1][:2])]:
                    for j, (w, k) in enumerate(order):
                        parts["acoustic"].append((start+t/4+.013*j, Note(k, .88, power*.59).param(string=w)))
        if 24 <= i < 32:
            tick = 0
            for group in SOLO[i-24].split():
                w, words = group.split(":")
                for j, word in enumerate(words.split(",")):
                    k, n = map(int, word.split("/"))
                    if k:
                        note = Note(k, Q(n, 4), power*(1.06 if j == 0 else .87)).param(string=int(w), legato=j>0)
                        if n >= 4:
                            note = note.param(vibrato=.135, vibrato_rate=5.3, vibrato_delay=.24)
                        add("electric", tick, note)
                    tick += n
            assert tick == 12
        if 8 <= i < 20 or 24 <= i < 32:
            wire = 3 if root >= 33 else 4
            rhythm = [(0, 0, 6), (6, 7, 4)] if i < 12 else [(0, 0, 5), (5, 0, 1), (6, 7, 3), (10, 0, 2)]
            for t, step, n in rhythm:
                style = "mute" if n == 1 else "thumb" if i >= 24 and not t else "finger"
                note = Note(root+step, n/4-.045, power*(1. if not t else .78))
                add("bass", t, note.param(string=wire, technique=style))
            for t in (0, 5, 8) if i >= 24 else (0, 8):
                add("drums", t, hit("kick", .12, power*(1.08 if not t else .79)))
            if i >= 12:
                add("drums", 6, hit("snare", .09, power*1.03))
            for t in range(0, 12, 2):
                add("drums", t, hit("ride" if i >= 24 else "hat", .12, power*(.62 if t in (0, 6) else .39)))
            if i in (12, 24, 28):
                add("drums", 0, hit("crash", .1, .41))
        if i in (7, 11, 19, 23, 31):
            for j, drum in enumerate(("tom_mid", "tom_lo", "tom_floor")):
                add("drums", 9+j, hit(drum, .12, power*(.58+.18*j)))
    music = None
    for name, events in parts.items():
        part = tracks[name](place(events, length=3*len(FORM)))
        music = part if music is None else music | part
    return Song(music, title="Salt Lanterns", meter="6/8", key="E minor", seed=804, bpm=76,
                sample_rate=44100, tempo=TEMPO, loudness=-21.)


path = os.getenv("NOTES_ENSEMBLE")
song = build(json.loads(Path(path).read_text(encoding="utf-8")) if path else {})
