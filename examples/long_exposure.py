"""Long Exposure. A clean electric line, piano answers and a single bowed bass line.

NOTES_COIL_TONE selects stock, fsbs, fsbs-even or egfx. NOTES_TRIO=0 isolates the
pickup, without space or accompaniment. The guitar events never change.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import (
    Cello,
    CoilResponse,
    Delay,
    Filter,
    Note,
    Piano,
    Rest,
    Reverb,
    SingleCoilGuitar,
    Song,
    Track,
    cat,
    place,
)

OPEN = (64, 59, 55, 50, 45, 40)


def guitar_part():
    notes = []

    def strike(bar, at, string, fret, length, velocity, **touch):
        start = 4*bar + Fraction(str(at))
        n = Note(OPEN[string-1]+fret, Fraction(str(length)), velocity)
        notes.append((start, n.param(string=string, **touch)))

    def opening(bar, vel):
        strike(bar, 0, 6, 0, 3.78, .72*vel)
        strike(bar, .52, 4, 2, 2.98, .60*vel)
        strike(bar, .98, 3, 1, 2.58, .69*vel)
        strike(bar, 1.48, 2, 0, 1.98, .72*vel)
        strike(bar, 1.98, 1, 2, .47, vel)
        strike(bar, 2.46, 1, 4, 1.31, .94*vel, legato=True, vibrato=.08)
        strike(bar+1, 0, 5, 6, 3.75, .73*vel)
        strike(bar+1, .52, 3, 4, 2.94, .64*vel)
        strike(bar+1, 1.02, 2, 4, 2.39, .76*vel)

    opening(0, .66)
    strike(1, 1.52, 1, 2, 1.35, .57)
    strike(1, 3.04, 1, 4, .44, .54)
    strike(1, 3.52, 1, 7, .45, .62)
    # First long answer. The piano takes the space before the next pickup.
    strike(2, 0, 1, 9, 3.58, .71, vibrato=.115, vibrato_delay=.52, slide=-1.24, slide_time=.085)
    strike(3, .11, 1, 7, .59, .54)
    strike(3, .77, 1, 5, 2.55, .63, legato=True, vibrato=.09, vibrato_delay=.29)
    strike(3, 3.51, 2, 5, .41, .47)
    strike(4, .03, 2, 9, 3.36, .69, slide=-2., vibrato=.105, vibrato_delay=.48)
    strike(4, 3.52, 2, 7, .41, .49)
    strike(5, 0, 2, 5, 1.66, .64, legato=True)
    strike(5, 2.53, 3, 6, .41, .52)
    strike(5, 3.02, 2, 5, .46, .56)
    strike(5, 3.49, 2, 7, .46, .62, legato=True)
    strike(6, 0, 1, 4, 2.54, .74, vibrato=.13, vibrato_delay=.28)
    strike(6, 2.72, 1, 7, .63, .67)
    strike(6, 3.43, 1, 9, .51, .70, legato=True)
    strike(7, .04, 1, 7, 2.58, .72, vibrato=.14, vibrato_delay=.25)

    # Move up an octave, stretching the opening two-note lift across the bar.
    strike(8, 0, 2, 10, .68, .68)
    strike(8, .74, 2, 12, 1.18, .72, legato=True)
    strike(8, 2.05, 1, 9, 1.32, .78, vibrato=.11)
    strike(8, 3.54, 1, 11, .38, .61)
    strike(9, .03, 1, 12, 3.32, .80, vibrato=.16, vibrato_delay=.48)
    strike(9, 3.5, 1, 9, .44, .66)
    strike(10, .02, 1, 14, .74, .82, slide=-2.)
    strike(10, .78, 1, 16, 2.46, .87, legato=True, vibrato=.19, vibrato_delay=.58)
    strike(10, 3.48, 1, 14, .46, .72)
    strike(11, .03, 1, 12, 1.52, .78)
    strike(11, 1.58, 1, 11, 1.56, .64, legato=True, vibrato=.08)
    opening(12, .59)
    strike(13, 1.56, 1, 2, 1.82, .53)
    strike(14, 0, 5, 0, 3.72, .46)
    strike(14, .53, 3, 2, 2.92, .37)
    strike(14, 1.04, 2, 2, 2.55, .45)
    strike(14, 1.53, 1, 0, .92, .49)
    strike(14, 2.54, 1, 2, 1.28, .52, legato=True)
    for k, (string, fret, vel) in enumerate([(6, 0, .47), (4, 2, .39), (3, 1, .41), (2, 0, .44), (1, 0, .56)]):
        strike(15, k*.08, string, fret, 3.92-k*.08, vel)
    return place(notes, length=64)


def piano_part():
    events = []
    # Thin, widely spaced chords. Right-hand figures only enter the guitar's rests.
    def key(beat, pitch, length, strength):
        events.append((Fraction(str(beat)), Note(pitch, Fraction(str(length)), strength)))

    for bar, root, pair, vel in [
        (2, 49, (59, 64), .52), (3, 45, (56, 61), .49), (4, 44, (59, 64), .47),
        (5, 45, (56, 61), .54), (6, 49, (59, 64), .56), (7, 47, (54, 64), .51),
        (8, 42, (57, 64), .58), (9, 45, (56, 61), .62), (10, 44, (59, 64), .65),
        (11, 47, (54, 64), .55), (12, 40, (56, 63), .44), (14, 45, (56, 61), .40),
    ]:
        key(4*bar+.035, root, 3.22, vel*.84)
        key(4*bar+.62, pair[0], 2.22, vel*.83)
        key(4*bar+.65, pair[1], .84 if bar == 11 else 1.86 if bar == 7 else 2.14, vel)
    for beat, pitch, dur, level in [(10.68, 68, .47, .47), (11.24, 66, .27, .43), (11.54, 64, .75, .49),
                                    (21.71, 68, .38, .51), (22.14, 64, .69, .46),
                                    (30.65, 63, .65, .56), (31.46, 66, .4, .53),
                                    (35.32, 57, .41, .56), (38.82, 64, .82, .49),
                                    (46.66, 63, .38, .46), (47.16, 59, .6, .41),
                                    (53.61, 59, 1., .42), (54.52, 54, .81, .39),
                                    (60.13, 47, 3.46, .33), (60.18, 56, 3.38, .38)]:
        key(beat, pitch, dur, level)
    return place(events, length=64)


def cello_part():
    strokes = [Rest(16)]
    for bar, (pitch, vel) in enumerate([(44, .43), (45, .5), (49, .49), (47, .51),
                                        (42, .55), (45, .55), (44, .57), (47, .53),
                                        (40, .44), (39, .38), (45, .4), (40, .41)], 4):
        curve = ((0., -7.), (.38, 1.), (.67, .2), (1., -16. if bar == 15 else -5.))
        strokes.append(Note(pitch, 4, vel).bow_dynamics(curve))
    return cat(*strokes)


def build(tone='fsbs-even', trio=True):
    if tone == 'fsbs-even':
        profile = CoilResponse.preset('fsbs', secondary=1.)
    else:
        profile = None if tone == 'stock' else CoilResponse.preset(tone)
    source = SingleCoilGuitar(pickup='bridge', amplified=False, fret_damping=1., response=profile)
    space = [Delay(time=.75, feedback=.20, mix=.085, tone=2600), Reverb(size=.52, mix=.17)] if trio else []
    music = Track('electric', source, fx=space)(guitar_part())
    if trio:
        piano = Track('piano', Piano(model='hammer_damped', release=.17), gain=19., pan=.21,
                      fx=[Filter(kind='highpass', cutoff=100), Reverb(size=.45, damp=.57, mix=.16)])
        cello = Track('cello', Cello(pressure=.46, vibrato=.065, bow_noise=.032, release=.23, bow_noise_lowpass=4000.),
                      pan=-.2, gain=-1.2, fx=[Reverb(size=.45, damp=.55, mix=.135)])
        music = music | piano(piano_part()) | cello(cello_part())
    tempo = [(0, 74), (8, 77), (16, 80), (32, 83), (44, 77), (48, 74), (56, 68), (59, 60), (60, 55)]
    return Song(music, title='Long Exposure', key='E major', tempo=tempo, sample_rate=44100, seed=571, loudness=-21.)


song = build(os.environ.get('NOTES_COIL_TONE', 'fsbs-even'), os.environ.get('NOTES_TRIO', '1') == '1')
