"""Breakwater. One guitar, fingerstyle opening and a brushed 6/8 refrain.

NOTES_STEEL=steel (default), plain (same performance, waveguide) or
touch (dry dynamics, string choices and two isolated chord voicings).
"""
import os
from fractions import Fraction

from notes import AcousticGuitar, Note, Room, Song, SteelGuitar, Track, place, strum

X = None
AM = (X, 0, 2, 2, 1, 0)
C = (X, 3, 2, 0, 1, 0)
F = (X, X, 3, 2, 1, 0)
G = (3, 2, 0, 0, 0, 3)
DM = (X, X, 0, 2, 3, 1)
E7 = (0, 2, 0, 1, 0, 0)
TUNING = (64, 59, 55, 50, 45, 40)


def note(string, fret, dur, vel, **params):
    return Note(TUNING[string-1]+fret, dur, vel).param(string=string, **params)


def touch():
    # The same E, first by touch, then on three different strings.
    events = []
    for i, velocity in enumerate((.35, .63, .90)):
        events.append((i*2, note(1, 0, 1.65, velocity)))
    for i, string in enumerate((1, 2, 3)):
        events.append((6+i*2, note(string, 64-TUNING[string-1], 1.65, .68)))
    events.extend([(12, strum(C, 2.8, spread=.12, vel=.67)),
                   (15, strum(AM, 3.9, spread=.105, direction='up', vel=.67))])
    return Song(Track('steel', SteelGuitar())(place(events)), bpm=75, seed=349, key='A minor',
                sample_rate=44100, title='Touch and strings', loudness=-23.)


def breakwater(plain=False):
    events = []

    def put(bar, at, music):
        events.append((3*bar+Fraction(str(at)), music))

    def finger(bar, shape, contour, weight):
        root = next(i for i, f in enumerate(shape) if f is not X)
        # Alternate a held thumb and the inner strings. Leave the top
        # two strings to the melody, including rests after each answer.
        for at, i, gate, vel in [(0, root, 1.44, .60), (.51, 3, .92, .42),
                                 (1.49, 2, 1.39, .50), (2.008, 3, .77, .39)]:
            if bar in (3, 7, 19, 22) and at > 1.6:
                continue
            put(bar, at, note(6-i, shape[i], gate, vel*weight, pick_hardness=.37))
        # Bring out the top line without hardening the attack. Keep the
        # expression and the balance identical in both performances.
        lift = 5.5 if bar < 4 else 3.6 if bar < 8 else 2.8 if bar < 20 else 4.5
        for at, string, fret, gate, vel, slur in contour:
            put(bar, at, note(string, fret, gate, vel*weight, legato=bool(slur),
                              source_gain_db=lift+1.4*slur))

    # Entries are beat, string, fret, gate, velocity and left-hand attack.
    call = [(0.025, 1, 0, .66, .79, 0), (.76, 1, 3, .26, .77, 0),
            (1.02, 1, 0, .46, .78, 1), (1.56, 2, 1, 1.25, .71, 0)]
    reply = [(.027, 2, 3, .91, .75, 0), (1., 2, 1, .49, .72, 1),
             (1.55, 2, 0, .65, .71, 0), (2.45, 1, 0, .45, .6, 0)]
    rise = [(.03, 1, 1, 1.36, .76, 0), (1.53, 1, 0, .47, .72, 0),
            (2.02, 2, 3, .41, .70, 0), (2.52, 2, 1, .4, .65, 0)]
    for bar, (shape, line, weight) in enumerate([
        (AM, call, .87), (G, reply, .86), (DM, rise, .93),
        (E7, [(.015, 2, 0, 1.8, .70, 0), (2.57, 2, 3, .36, .62, 0)], .82),
        (C, call, 1.), (F, [(.04, 2, 1, .8, .66, 0), (.98, 2, 3, .45, .74, 0),
                            (1.52, 1, 0, 1.31, .76, 0)], .97),
        (DM, rise, 1.02), (E7, [(.035, 2, 0, 1.34, .68, 0), (1.58, 1, 0, .64, .75, 0),
                                (2.47, 1, 3, .39, .78, 0)], .93)
    ]):
        finger(bar, shape, line, weight)

    # Move the melody onto the edge of each brush. The fifth fret on
    # high E against open A is reached after lifting the inner voices.
    brushes = [(AM, 3, 0), (C, 3, 0), (F, 0, 1), (G, 3, 3), (AM, 3, 0), (F, 1, 0), (DM, 1, 0)]
    for i, (shape, top, end) in enumerate(brushes):
        bar = 8+i
        accent = (1., .91, .97, .94, 1.04, .99, .95)[i]
        put(bar, 0, strum(shape[:-1]+(top,), .93, vel=.8*accent, spread=.056))
        if i in (0, 4):
            put(bar, 1, note(1, 5, .42, .88, vibrato=.08, vibrato_delay=.08))
        elif i != 3:
            put(bar, 1, strum((X, X, X, *shape[3:5], top), .33, vel=.51, spread=.028, direction='up'))
        put(bar, 1.51, strum((X, X, *shape[2:5], end), .85, vel=.72*accent, spread=.068))
        if i in (2, 6):
            put(bar, 2.5, note(2, 3, .4, .76))
        else:
            put(bar, 2.48, strum((X, X, X, *shape[3:5], end), .38, vel=.55, direction='up', spread=.026))
    put(15, 0, strum(E7, 1.45, vel=.85, spread=.13))
    put(15, 2, note(2, 0, .45, .58))
    put(15, 2.5, note(2, 3, .42, .68))

    finger(16, AM, call, 1.)
    finger(17, G, reply, .94)
    finger(18, F, rise, .87)
    finger(19, C, [(.035, 1, 0, 1.91, .73, 0), (2.52, 2, 1, .37, .61, 0)], .88)
    finger(20, DM, [(.018, 2, 3, .88, .75, 0), (1., 1, 0, .43, .73, 0),
                    (1.55, 1, 1, .84, .77, 0), (2.5, 1, 0, .39, .72, 1)], .94)
    finger(21, AM, [(0.028, 2, 1, 1.34, .74, 0), (1.52, 1, 0, 1.1, .72, 0)], .88)
    finger(22, E7, [(.016, 2, 3, .83, .67, 0), (1.02, 2, 1, .46, .65, 1),
                    (1.54, 2, 0, .96, .64, 0)], .80)
    put(23, 0, strum((X, 0, 2, 2, 1, X), 4.5, vel=.57, spread=.23))
    put(23, .79, note(1, 0, 3.64, .56))
    guitar = AcousticGuitar(fretting=True, body_sampling='fixed', damp_replucks=True) if plain else SteelGuitar()
    track = Track('guitar', guitar, fx=(Room(size=.47, decay=.62, damp=.6, mix=.16),))
    return Song(track(place(events)), bpm=92, meter='6/8', key='A minor', title='Breakwater',
                tempo=[(0, 92), (9, 87), (12, 94), (21, 88), (24, 99), (36, 102),
                       (45, 92), (48, 94), (57, 90), (63, 88), (66, 80), (69, 71)],
                sample_rate=44100, seed=239, loudness=-23.)


version = os.environ.get('NOTES_STEEL', 'steel')
if version not in ('plain', 'steel', 'touch'):
    raise ValueError('unknown NOTES_STEEL version')
song = touch() if version == 'touch' else breakwater(version == 'plain')
