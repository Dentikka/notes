"""Meltwater. A duet in 5/8 and an isolated cello study.

NOTES_MELTWATER=duet, slur, original, strings or old_strings. The first
three share all notes, accents, vibrato, tempo, room and expression curves.
No external audio, impulse response or recorded phase is used.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import Cello, Note, Rest, Room, Song, Track, Violin, cat

# Each line spans two bars. The last field is the attack into a note:
# 0 keeps the bow moving, 1 changes direction, 2 lifts it briefly.
THEME = [(50, 1, .66, 0), (50, 1, .51, 1), (53, 1, .62, 0), (57, 2, .75, 1),
         (55, 2, .65, 1), (53, 1, .56, 0), (52, 2, .54, 1)]
ANSWER = [(48, 1, .62, 0), (48, 1, .46, 1), (52, 1, .58, 0), (55, 2, .71, 1),
          (57, 1, .69, 1), (55, 1, .61, 0), (52, 1, .56, 0), (50, 2, .59, 1)]

CELLO = [
    THEME,
    [(50, 3, .51, 0), (45, 2, .47, 1), (43, 3, .57, 1), (46, 2, .52, 0)],
    [(48, 3, .51, 0), (43, 2, .45, 1), (41, 3, .56, 1), (45, 2, .5, 0)],
    [(46, 2, .52, 0), (48, 1, .51, 0), (50, 2, .62, 1), (45, 3, .64, 1), (52, 2, .5, 0)],
    [(43, 3, .56, 0), (50, 2, .49, 1), (46, 3, .55, 1), (41, 2, .48, 1)],
    [(48, 3, .66, 0), (55, 2, .54, 1), (45, 3, .7, 1), (49, 2, .58, 0)],
    [(50, 1, .72, 0), (50, 1, .57, 1), (53, 1, .68, 0), (57, 2, .81, 1),
     (58, 2, .76, 1), (57, 1, .58, 0), (55, 2, .63, 1)],
    ANSWER,
    [(46, 3, .55, 0), (53, 2, .47, 1), (45, 3, .6, 1), (52, 2, .5, 0)],
    [(50, 3, .65, 0), (45, 2, .48, 1), (38, 5, .47, 2)],
]

VIOLIN = [
    [],
    [(p+12, n, v, attack) for p, n, v, attack in THEME],
    [(p+12, n, v, attack) for p, n, v, attack in ANSWER],
    [(65, 1, .62, 0), (67, 1, .6, 0), (69, 1, .66, 0), (74, 2, .76, 1),
     (73, 2, .62, 1), (71, 1, .51, 0), (69, 2, .59, 0)],
    [(70, 3, .64, 0), (69, 1, .55, 1), (67, 1, .55, 0), (65, 3, .67, 1), (62, 2, .48, 0)],
    [(64, 1, .63, 0), (67, 1, .67, 0), (72, 1, .73, 0), (76, 2, .81, 1),
     (76, 2, .76, 2), (73, 1, .62, 0), (69, 2, .59, 1)],
    [(65, 5, .49, 0), (62, 5, .41, 1)],
    [(60, 3, .43, 0), (64, 2, .5, 1), (65, 3, .51, 1), (62, 2, .44, 0)],
    [(62, 1, .63, 0), (62, 1, .51, 1), (65, 1, .65, 0), (69, 2, .68, 1),
     (67, 2, .58, 1), (64, 1, .48, 0), (61, 2, .5, 0)],
    [(62, 3, .6, 0), (69, 2, .45, 1), (62, 5, .39, 2)],
]


def line(chart, violin, turns):
    result = []
    for i, block in enumerate(chart):
        if not block:
            result.append(Rest(5))
            continue
        notes = []
        name = f'phrase-{i}'
        for p, length, velocity, attack in block:
            n = Note(p, Fraction(length, 2), velocity)
            if attack and turns:
                width = (.065 if velocity > .67 else .092) if violin else .115
                n = n.rebow(name, brake=width*.90, recovery=width*1.1, residual_db=-14.,
                            pause=.077 if attack == 2 else 0.)
            notes.append(n)
        rise = 3.2 if i in (3, 5, 6) else 1.7
        fall = -8. if i == 9 else -2.7
        phrase = cat(notes).slur(name, transition=.011, dip_db=4., dip_time=.096)
        assert phrase.dur == 5
        result.append(phrase.bow_dynamics([(0., -1.5), (.38, rise), (.72, .6), (1., fall)]))
    return cat(result)


def duet(mode):
    room = Room(size=.49, mix=.18, decay=.81, damp=.57)
    v = Violin(vibrato=.115, vibrato_rate=5.47, pressure=.49, bow_noise=.016, bow_noise_lowpass=5100.,
               vibrato_profile=((0., .45, .97), (.46, 1.1, 1.04), (1., .64, .94)))
    c = Cello if mode == 'original' else Cello.stopped
    lower = c(vibrato=.079, pressure=.55, bow_noise=.02, bow_noise_lowpass=4050.,
              vibrato_profile=((0., .3, .91), (.64, 1., 1.), (1., .62, .96)))
    high = Track('violin', v, pan=-.25, fx=(room,), gain=-2.5)(line(VIOLIN, True, mode == 'duet'))
    low = Track('cello', lower, pan=.21, fx=(room,))(line(CELLO, False, mode == 'duet'))
    tempo = [(0, 76), (5, 80), (15, 85), (25, 88), (30, 82), (40, 78), (45, 68), (47.5, 55)]
    return Song(high | low, bpm=76, tempo=tempo, key='D minor', meter='5/8',
                title='Meltwater', sample_rate=44100, seed=621, loudness=-22.)


def open_strings(old):
    # First four notes are a dry, even-velocity comparison. Then play A3
    # at three relative bow speeds and D3 at three contact positions.
    kit = Cello if old else Cello.open_strings
    tracks = []
    for i, (pitch, pos, speed) in enumerate([(36, 0., 0.), (43, 0., 0.), (50, 0., 0.), (57, 0., 0.),
                                              (57, 0., -.9), (57, 0., 0.), (57, 0., .9),
                                              (50, -1., 0.), (50, 0., 0.), (50, 1., 0.)]):
        source = kit(vibrato=0.) if old else kit(bow_position=pos, bow_speed=speed)
        tracks.append(Track(f'note-{i}', source)(Note(pitch, 1.56, .65).shift(i*2)))
    from notes import stack
    return Song(stack(tracks), bpm=72, sample_rate=44100, title='Open strings', seed=239, loudness=-23.)


def build(mode):
    if mode in ('strings', 'old_strings'):
        return open_strings(mode == 'old_strings')
    if mode not in ('duet', 'original', 'slur'):
        raise ValueError('unknown NOTES_MELTWATER version')
    return duet(mode)


song = build(os.environ.get('NOTES_MELTWATER', 'duet'))
