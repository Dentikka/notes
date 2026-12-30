"""Floor Call. Alternating 3+2+2 and 2+2+3, with the low drum exposed."""

import os

from notes import RockKit, Song, Track, hit, place


def build(strike, rebound=0., ring=0., impact=0.):
    kit = RockKit.acoustic(kick_rebound=0.5, floor_contact=1.0, floor_strike=strike,
                           floor_rebound=rebound, floor_ring=ring, floor_impact=impact)
    hits = []
    figures = [
        [(0, 0.86), (4, 0.32), (6, 0.72), (10, 0.62), (13, 0.37)],
        [(0, 0.83), (3, 0.43), (4, 0.68), (8, 0.76), (11, 0.35), (12, 0.56)],
        [(0, 0.91), (6, 0.75), (10, 0.67)],
        [(0, 0.87), (4, 0.77), (8, 0.80), (10, 0.57), (12, 0.72), (13, 0.46)],
        [(0, 0.88), (5, 0.4), (6, 0.68), (10, 0.79), (13, 0.45)],
        [(0, 0.85), (4, 0.77), (8, 0.94)],
    ]
    for bar, figure in enumerate(figures):
        start = 3.5 * bar
        for tick, velocity in figure:
            hits.append((start + tick / 4, hit("tom_floor", 0.12, velocity)))
        if bar in (2, 3, 4):
            for tick in (0, 8):
                hits.append((start + tick / 4, hit("kick", 0.12, 0.70)))
            for tick in (4, 12):
                hits.append((start + tick / 4 + 0.012, hit("snare", 0.12, 0.66)))
        if bar in (2, 4):
            for tick, drum in [(3, "tom_hi"), (4, "tom_mid"), (9, "tom_lo")]:
                hits.append((start + tick / 4, hit(drum, 0.11, 0.52)))
    return Song(
        Track("kit", kit)(place(hits, length=21)),
        title="Floor Call",
        meter="7/8",
        bpm=105,
        seed=613,
        sample_rate=44100,
        loudness=-24.0,
    )


song = build({"before": 0.0, "after": 1.0}[os.getenv("NOTES_FLOOR", "after")],
             float(os.getenv("NOTES_FLOOR_REBOUND", "0")), float(os.getenv("NOTES_FLOOR_RING", "0")),
             float(os.getenv("NOTES_FLOOR_IMPACT", "0")))
