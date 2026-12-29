"""Red Pendulum. A repeated-key figure changes hands in a piano study."""
import os
from fractions import Fraction as Q

from notes import Note, Piano, Song, Track, place


def build(reset):
    notes = []

    def add(bar, tick, key, width, velocity):
        notes.append((4*bar+Q(tick, 4), Note(key, Q(width, 8), velocity)))

    # Five sixteenths on one key, then a short cantabile answer.
    for bar, (key, bass, third, line) in enumerate([
        (69, 38, 53, (72, 70, 69, 65)),
        (67, 34, 50, (70, 69, 67, 62)),
        (65, 33, 48, (69, 67, 65, 64)),
        (64, 33, 49, (67, 65, 64, 61)),
    ]):
        for tick, accent in enumerate((.87, .78, .81, .85, .92)):
            add(bar, tick, key, 1, accent-.018*bar)
        add(bar, 0, bass, 11, .56)
        add(bar, 6, third, 12, .43)
        for t, k, n, v in zip((6, 9, 10, 12), line, (5, 1, 3, 7), (.75, .5, .61, .54), strict=True):
            add(bar, t, k, n, v)
    for bar, (key, top) in enumerate([(50, 77), (46, 74), (43, 70), (45, 73)], 4):
        for tick, accent in enumerate((.77, .70, .72, .77, .84)):
            add(bar, tick, key, 1, accent)
        add(bar, 0, top, 11, .68)
        add(bar, 6, key+7, 7, .45)
        add(bar, 8, (76, 72, 69, 71)[bar-4], 5, .55)
        add(bar, 12, top-4 if bar == 7 else top-5, 7, .46)
    for t, k in enumerate((69, 69, 69, 69, 69, 70, 72, 74)):
        add(8, t, k, 1, .7+.03*t)
    for t, k, n in [(8, 77, 5), (11, 76, 1), (12, 72, 7)]:
        add(8, t, k, n, .66)
    add(8, 0, 38, 20, .74)
    for j, k in enumerate((38, 45, 53, 62, 69, 74)):
        add(9, j, k, 29-2*j, .42+.018*j)
    piano = Piano.grand(register_model="balanced", damper_model="graded", restrike=1.,
                        repetition_damping=1., hammer_reset=.5, key_return=1., forte_reset=reset,
                        unison_motion=1., touch_voicing=1., stretch_tuning=1., stereo_width=.75)
    return Song(Track("grand", piano)(place(notes, length=40)), title="Red Pendulum", key="D minor",
                bpm=96, tempo=[(0, 96), (8, 101), (16, 94), (24, 99), (32, 103), (35, 83), (36, 67)],
                sample_rate=44100, seed=715, loudness=-22.)


song = build(float(os.getenv("NOTES_FORTE_RESET", "1")))
