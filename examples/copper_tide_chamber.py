"""Copper Tide. A sixteen-bar chamber rock study in E minor."""
import os
from dataclasses import replace
from fractions import Fraction as Q

from notes import Note, Song, cat, hit, place
from notes.ensemble import studio_ensemble
from notes.rock import finger_vibrato

# Bass key, piano inversion and guitar frets, lowest wire first.
CHORDS = {
    "e": (28, (55, 59, 66), "022000"),
    "C": (36, (55, 60, 64), "x32010"),
    "G": (31, (55, 59, 62), "320003"),
    "D": (38, (54, 57, 62), "xx0232"),
    "a": (33, (52, 57, 60), "x02210"),
    "B": (35, (54, 59, 63), "x24442"),
}
FORM = "eCGDeCaBCGDeaBCe"
POWER = (.48, .54, .58, .48, .63, .67, .72, .62, .78, .81, .86, .73, .66, .72, .54, .38)
# Sixteenth-note lengths. Leave space between bow changes.
THEME = (
    ((59, 3), (64, 2), (66, 1), (67, 5)),
    ((64, 5), (62, 1), (60, 3), (59, 2)),
    ((59, 3), (62, 2), (64, 1), (62, 3), (59, 2)),
    ((57, 6), (54, 4)),
    ((71, 3), (76, 2), (78, 1), (79, 5)),
    ((76, 4), (74, 2), (72, 3), (71, 2)),
    ((69, 3), (72, 2), (76, 1), (79, 3), (76, 2)),
    ((78, 6), (75, 4)),
    ((71, 2), (72, 2), (76, 2), (79, 5)),
    ((79, 3), (78, 1), (76, 2), (74, 5)),
    ((74, 3), (76, 2), (78, 1), (81, 3), (78, 2)),
    ((79, 5), (76, 1), (71, 5)),
    ((69, 3), (72, 2), (76, 1), (79, 5)),
    ((78, 4), (76, 2), (75, 4)),
    ((59, 3), (64, 2), (66, 1), (67, 5)),
    ((64, 11),),
)


def build(profile="chamber_rock"):
    band = studio_ensemble(profile=profile, electric_pickup="couple")
    band["acoustic"] = replace(band["acoustic"], gain=-2.)
    events = {name: [] for name in band}
    for i, symbol in enumerate(FORM):
        start = 3*i
        root, keys, frets = CHORDS[symbol]
        v = POWER[i]

        def add(name, step, event, origin=start):
            events[name].append((origin+Q(step, 4), event))

        if 8 <= i < 12:
            tick = 0
            for j, (key, width) in enumerate(THEME[i]):
                note = Note(key, Q(width, 4), v*(1.04 if not j else .91))
                pulses = finger_vibrato(width*.17, seed=31*i+j, strength=.46)
                if pulses:
                    note = note.param(vibrato_pulses=pulses)
                add("electric", tick, note.param(string=1, legato=bool(j), pick_hardness=.38))
                tick += width
        else:
            lead = "cello" if i < 4 or i >= 14 else "violin"
            notes = [Note(key, Q(width, 4), v*(.83 if width == 1 else 1.)) for key, width in THEME[i]]
            line = cat(notes)
            if len(notes) > 1:
                line = line.slur(f"rain-{i}", transition=.048, dip_db=1.8)
            add(lead, 0, line.bow_dynamics([(0., -1.), (.55, 1.8), (1., -2.6)]))
        if i < 4 or 8 <= i < 12 or i >= 14:
            add("piano", 0, Note(root+12, 2.46, v*.85))
            for j, key in enumerate(keys):
                add("piano", (0, 2, 4)[j] if i < 4 else 0, Note(key, 1.52, v*.66))
            if i in (0, 2, 14):
                add("piano", 9, Note(83, .09, .30))
                add("piano", 10, Note(79, .085, .27))
            if i == 15:
                add("piano", 6, Note(76, 1.5, .34))
        if 3 <= i < 14:
            wires = [(6-j, p+int(f)) for j, (p, f) in enumerate(zip((40, 45, 50, 55, 59, 64), frets, strict=True))
                     if f != "x"]
            for j, index in enumerate((0, -2, -1, -3, -2, -1)):
                if 8 <= i < 12 and j not in (0, 3, 5):
                    continue
                wire, key = wires[index]
                add("acoustic", 2*j, Note(key, .85, v*(.8 if j in (0, 3) else .62)).param(
                    string=wire, pick_hardness=.4, pick_spread=31.))
        if 4 <= i < 15:
            for tick, key, width in [(0, root, 5), (6, root+7, 3), (10, root, 1)]:
                if i == 14 and tick:
                    continue
                wire = 4 if key < 33 else 3 if key < 38 else 2 if key < 43 else 1
                add("bass", tick, Note(key, Q(width, 4), v*(1.04 if not tick else .86)).param(
                    string=wire, technique="finger" if tick != 10 else "mute"))
            if i != 14:
                for tick in (0, 5, 9) if 8 <= i < 12 else (0, 9):
                    add("drums", tick, hit("kick", .12, v))
                add("drums", 6, hit("snare", .13, v*.98))
                if i in (5, 9, 12):
                    add("drums", 4, hit("snare", .08, .27))
                for tick in range(0, 12, 2):
                    add("drums", tick, hit("ride" if 8 <= i < 12 else "hat", .1, v*(.55 if tick%6 == 0 else .34)))
                if i in (4, 8, 12):
                    add("drums", 0, hit("crash", .2, .38))
        if i in (3, 7, 11, 13):
            for tick, drum in zip((9, 10, 11), ("tom_hi", "tom_mid", "tom_floor"), strict=True):
                add("drums", tick, hit(drum, .13, v*(tick-4)/8.))

    music = None
    for name, part in events.items():
        track = band[name](place(part, length=48))
        music = track if music is None else music | track
    return Song(music, title="Copper Tide", meter="6/8", key="E minor", seed=839, bpm=84,
                tempo=[(0, 81), (12, 87), (24, 93), (36, 87), (42, 75), (45, 66)], loudness=-19., sample_rate=44100)


song = build(os.getenv("NOTES_COPPER_PROFILE", "chamber_rock"))
