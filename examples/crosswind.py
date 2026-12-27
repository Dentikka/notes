"""Crosswind. A short violin and cello duet with independent bow envelopes.

NOTES_BOW_MODE: plain, level, responsive, filtered or voiced.
Only voiced needs NOTES_BOW_TABLE, the numeric calibration JSON.
The MIDI part and slurs stay the same in all versions.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

from notes import Cello, Note, Rest, Song, Track, Violin, cat
from notes.engine import build_instrument

# The first note opens into a three-note falling figure. Leave a breath
# before the next player repeats the figure in a different register.
CALL = ((0., -10.), (.38, 4.), (.64, 1.), (1., -6.))
RISE = ((0., -7.), (.38, -3.), (.84, 5.), (1., 2.))
FALL = ((0., 4.), (.28, 2.), (.65, -3.), (1., -10.))
ARCH = ((0., -7.), (.27, 0.), (.60, 5.), (.86, 0.), (1., -6.))
CLOSE = ((0., -1.), (.2, 1.), (.55, -4.), (.85, -12.), (1., -21.))

# Each row is a four-beat stroke or silence. MIDI, beats, touch.
CELLO = (
    (CALL, [(52, 2., .64), (50, .5, .61), (47, .5, .58), (43, .85, .55)]),
    (ARCH, [(40, 4., .49)]),
    (RISE, [(48, 1.5, .51), (47, .5, .48), (45, 1., .50), (43, 1., .54)]),
    (FALL, [(38, 2.5, .57), (45, 1.25, .48)]),
    (CALL, [(48, 2., .65), (47, .5, .61), (43, .5, .55), (40, .9, .55)]),
    (RISE, [(45, 2., .54), (48, 1., .60), (50, 1., .58)]),
    (FALL, [(47, 1.5, .63), (42, .5, .55), (47, 2., .62)]),
    (CLOSE, [(40, 4., .53)]),
)
VIOLIN = (
    ((), []),
    (CALL, [(76, 2., .60), (74, .5, .57), (71, .5, .57), (67, .92, .53)]),
    (FALL, [(64, 1.5, .61), (67, .5, .58), (72, 1., .63), (71, 1., .60)]),
    (ARCH, [(69, 2.5, .59), (66, 1.25, .48)]),
    (RISE, [(64, 1.5, .42), (67, .5, .48), (71, 1., .47), (67, .86, .51)]),
    (RISE, [(72, 1., .62), (76, 1., .66), (79, 1.5, .7), (78, .5, .65)]),
    (FALL, [(78, 1.5, .64), (76, .5, .56), (75, 2., .59)]),
    (CLOSE, [(76, 2., .61), (71, .5, .51), (67, .5, .49), (64, 1., .46)]),
)


def line(name, rows, mode, profiles):
    source = Violin() if name == 'violin' else Cello()
    if mode == 'voiced':
        if not profiles:
            raise ValueError('voiced mode needs NOTES_BOW_TABLE')
        source = build_instrument(profiles[name]['instrument'])
    if mode == 'filtered' and name == 'cello':
        source = replace(source, bow_noise=.075, bow_noise_highpass=280., bow_noise_lowpass=1500.)
    if mode == 'level':
        source = replace(source, bow_tilt=0., bow_noise_response=0.)
    strokes = []
    for i, (points, notes) in enumerate(rows):
        if not notes:
            strokes.append(Rest(4))
            continue
        passage = cat(*(Note(key, length, velocity) for key, length, velocity in notes))
        passage = passage.slur(f'{name}-{i}', transition=.025 if name == 'violin' else .035,
                               dip_db=3., dip_time=.105)
        if mode != 'plain':
            passage = passage.bow_dynamics(points)
        strokes.append(passage)
        if passage.dur < 4:
            strokes.append(Rest(4-passage.dur))
    # Keep the low voice audible after the violin enters.
    track = Track(name, source, pan=-.17 if name == 'violin' else .17, gain=0. if name == 'violin' else 1.5)
    return track(cat(*strokes))


def build(mode='responsive', profiles=None):
    if mode not in ('plain', 'level', 'responsive', 'filtered', 'voiced'):
        raise ValueError('unknown bow mode')
    duet = line('cello', CELLO, mode, profiles) | line('violin', VIOLIN, mode, profiles)
    return Song(duet, bpm=82, key='E minor', tempo=[(0, 82), (8, 86), (14, 79), (16, 86), (20, 92),
                                                   (24, 81), (28, 74), (30, 65), (31, 57)],
                title='Crosswind', seed=271, sample_rate=44100, loudness=-22.)


table = os.environ.get('NOTES_BOW_TABLE')
song = build(os.environ.get('NOTES_BOW_MODE', 'responsive'), json.loads(Path(table).read_text()) if table else None)
