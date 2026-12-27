"""Night Ferry, a solo electric guitar miniature in 6/8.

NOTES_COIL=0 selects the spatial waveguide. NOTES_ROOM=0 leaves the dry
pickup output. NOTES_FRET_DAMPING=1 enables the late loss correction.
The score and tempo changes stay identical in all versions.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import ElectricGuitar, Note, Reverb, SingleCoilGuitar, Song, Track, place

OPEN = (64, 59, 55, 50, 45, 40)


def part():
    line = []

    def pluck(bar, eighth, string, fret, length, velocity, **touch):
        start = 3*bar+Fraction(str(eighth))/2
        value = Note(OPEN[string-1]+fret, Fraction(str(length))/2, velocity)
        line.append((start, value.param(string=string, **touch)))

    def figure(bar, bass, inside, top, amount):
        # Let inner voices ring under the upper melodic answer.
        pluck(bar, 0, *bass, 5.7, amount*.85)
        pluck(bar, 1.03, *inside[0], 4.52, amount*.66)
        pluck(bar, 2, *inside[1], 3.62, amount*.72)
        for t, string, fret, dur, accent, touch in top:
            pluck(bar, t, string, fret, dur, amount*accent, **touch)

    def verse(bar, level):
        figure(bar, (5, 2), [(4, 4), (3, 2)],
               [(3, 2, 3, 1.44, 1., {}), (4.5, 2, 2, .48, .77, {'legato': True}),
                (5, 2, 0, .85, .82, {})], level)
        figure(bar+1, (6, 3), [(4, 0), (3, 0)],
               [(3, 2, 0, .92, .91, {}), (4, 2, 3, 1.65, 1., {'vibrato': .06})], level*.95)
        figure(bar+2, (4, 0), [(3, 2), (2, 3)],
               [(3.02, 1, 2, 1.91, 1.04, {'vibrato': .085}), (5.02, 1, 0, .82, .72, {})], level)
        figure(bar+3, (5, 0), [(4, 2), (3, 2)],
               [(2.96, 2, 3, .97, .97, {}), (4, 2, 2, 1.44, .85, {'legato': True})], level*.92)

    verse(0, .68)
    # The same contour moves up the neck against a descending bass.
    figure(4, (5, 2), [(4, 4), (3, 4)],
           [(2.98, 1, 2, 1.41, 1., {}), (4.5, 1, 5, 1.36, .94, {})], .78)
    figure(5, (5, 0), [(4, 4), (3, 2)],
           [(3, 1, 5, .92, 1., {}), (4, 1, 3, .9, .88, {'legato': True}),
            (5, 1, 2, .8, .76, {})], .74)
    figure(6, (6, 3), [(4, 0), (3, 0)],
           [(3, 2, 3, 1., 1., {}), (4.07, 2, 0, 1.48, .87, {})], .77)
    figure(7, (6, 2), [(4, 2), (3, 3)],
           [(3.06, 2, 2, 1.8, .94, {}), (5, 1, 2, .76, .9, {})], .71)

    # Single line. The open lower strings leave room for the position shifts.
    for bar, root, sequence, level in (
        (8, (6, 0), [(0.06, 2, 8, 2.4, {'slide': -1.9}), (2.55, 2, 7, .42, {}),
                     (3, 2, 8, .93, {'legato': True}), (4, 1, 7, 1.79, {'vibrato': .12})], .78),
        (9, (5, 0), [(0.04, 1, 9, 2.84, {'vibrato': .16}), (3.08, 1, 7, .84, {}),
                     (4, 1, 5, 1.76, {'legato': True})], .85),
        (10, (4, 0), [(0.07, 1, 10, 3.53, {'vibrato': .18, 'vibrato_delay': .31}),
                      (4, 1, 9, .87, {}), (5, 1, 7, .82, {'legato': True})], .89),
        (11, (5, 2), [(0.06, 1, 5, 1.92, {}), (2.1, 1, 2, .86, {}),
                      (3.1, 2, 3, 2.06, {'vibrato': .08})], .72),
    ):
        pluck(bar, 0, *root, 5.43, level*.71)
        for j, (at, string, fret, dur, params) in enumerate(sequence):
            pluck(bar, at, string, fret, dur, level*(1., .77, .87, .97)[j], **params)

    verse(12, .64)
    # A two-bar suspended cadence resolves into a gently rolled B minor.
    figure(16, (6, 2), [(4, 2), (3, 3)],
           [(3, 2, 0, .92, .95, {}), (4, 2, 2, 1.54, .87, {})], .65)
    for i, (fret, vel) in enumerate([(2, .57), (4, .45), (4, .46), (3, .56), (2, .48)]):
        pluck(17, i*.09, 5-i, fret, 5.72-i*.09, vel)
    return place(line, length=54)


def build(coil=True, room=True, *, fret_damping=0.):
    pickup = 'neck'
    if coil:
        guitar = SingleCoilGuitar(pickup=pickup, amplified=False, fret_damping=fret_damping)
    else:
        guitar = ElectricGuitar(amplified=False, pickup=pickup, fretting=True, damp_replucks=True,
                                pickup_position=.27, pickup_width=.04, pickup_q=.7, level=.3)
    space = [Reverb(size=.52, mix=.18, damp=.57, predelay=.022)] if room else []
    music = Track('guitar', guitar, fx=space)(part())
    tempo = [(0, 89), (12, 93), (24, 96), (33, 87), (36, 90), (48, 82), (50, 74), (51, 65)]
    return Song(music, meter='6/8', tempo=tempo, key='B minor', seed=563, sample_rate=44100,
                title='Night Ferry', loudness=-21.)


song = build(os.environ.get('NOTES_COIL') != '0', os.environ.get('NOTES_ROOM') != '0',
             fret_damping=float(os.environ.get('NOTES_FRET_DAMPING', '0')))
