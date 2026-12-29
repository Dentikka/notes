"""Quiet Ferry. A rolling steel guitar in E, then a short passage of brushed chords."""

import json
import os
from fractions import Fraction as Q
from pathlib import Path

from notes import Note, Song, SteelGuitar, Track, place

# Low E to high E, -1 means that the string is not struck.
OPEN = (40, 45, 50, 55, 59, 64)
CHORDS = {
    "E": (0, 2, 2, 1, 0, 0),
    "A": (-1, 0, 2, 2, 0, 0),
    "B": (-1, 2, 1, 2, 0, 2),
    "C": (-1, 4, 2, 1, 0, 0),
    "F": (2, 4, 4, 2, 0, 0),
    "G": (4, 2, 2, 1, 0, 0),
}
# Upper notes enter in eighths against a continuous pattern on the inner strings.
BARS = [
    ("E", [(0, 64), (2, 68), (5, 71)]),
    ("A", [(0, 73), (3, 71), (4, 69)]),
    ("C", [(0, 68), (2, 64), (4, 68), (5, 69)]),
    ("B", [(0, 66), (3, 64), (5, 66)]),
    ("E", [(0, 68), (2, 71), (4, 76)]),
    ("G", [(0, 75), (2, 71), (5, 68)]),
    ("A", [(0, 69), (2, 73), (4, 71)]),
    ("B", [(0, 66), (3, 71)]),
    ("C", []),
    ("A", []),
    ("E", []),
    ("B", []),
    ("E", [(0, 64), (2, 68), (5, 71)]),
    ("A", [(0, 73), (3, 71), (4, 69)]),
    ("F", [(0, 66), (2, 69), (4, 68)]),
    ("E", [(0, 64), (3, 71), (4, 76)]),
]


def build(width, stiffness=(), losses=()):
    line = []
    for i, (name, melody) in enumerate(BARS):
        grip = CHORDS[name]
        played = [(6 - j, p + f) for j, (p, f) in enumerate(zip(OPEN, grip, strict=True)) if f >= 0]
        power = (0.74, 0.61, 0.66, 0.55, 0.72, 0.69, 0.74, 0.62, 0.77, 0.73, 0.85, 0.67, 0.68, 0.59, 0.56, 0.47)[i]

        def add(t, w, key, n, v, bar=i, **kw):
            line.append((3 * bar + t, Note(key, min(2.99 - t, n), v).param(string=w, **kw)))

        if melody:
            add(0, *played[0], 2.92, power, pick_hardness=0.54)
            for tick, j in [(1, 1), (2, 2), (3, 3), (4, 2), (5, 1)]:
                w, p = played[j]
                add(Q(tick, 2) + Q(1, 72), w, p, 0.85, power * (0.78 if tick == 3 else 0.57), pick_hardness=0.38)
            for tick, p in melody:
                add(Q(tick, 2) + Q(1, 32), 1, p, 1.58, power * 1.04, pick_hardness=0.47)
        else:
            for at, order, style, v in [
                (0, played, "brush_down", 0.92),
                (1.0, played[:-1][::-1][:3], "quick_up", 0.52),
                (1.5, played[1:], "quick_down", 0.77),
                (2.5, played[::-1][:3], "brush_up", 0.51),
            ]:
                for j, (w, p) in enumerate(order):
                    add(at + j * 0.022, w, p, 1.15, power * v * (1.0 - j * 0.04), strum_touch=style, pick_hardness=0.42)
    g = SteelGuitar.concert(body_coupling=(0.0, 1.0, 1.0), pick_edge=(1.0, 0.6), sympathetic=0.35,
                            stereo_width=width, open_stiffness=stiffness, fret_losses=losses)
    return Song(
        Track("steel", g)(place(line, length=48)),
        title="Quiet Ferry",
        key="E major",
        meter="6/8",
        bpm=86,
        seed=182,
        sample_rate=44100,
        loudness=-22.0,
        tempo=[(0, 82), (6, 87), (12, 90), (21, 84), (24, 94), (33, 86), (36, 82), (42, 76), (45, 60)],
    )


profile = os.getenv("NOTES_STEEL_PROFILE")
loss_path = os.getenv("NOTES_STEEL_LOSSES")
song = build(float(os.getenv("NOTES_FERRY", "1")),
             json.loads(Path(profile).read_text(encoding="utf-8"))["open_stiffness"] if profile else (),
             json.loads(Path(loss_path).read_text(encoding="utf-8")) if loss_path else ())
