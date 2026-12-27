"""Window Seat. One fingerpicked acoustic guitar in D major.

Set NOTES_FRETBOARD_BANK to a numeric bank and NOTES_FRETBOARD_MODE to
pooled, strings or oscillators. Without a bank, play the dry guitar.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from notes import AcousticGuitar, Note, Song, SpectralBank, SpectralGuide, Track, place
from notes.engine import build_instrument

TUNING = (64, 59, 55, 50, 45, 40)


def part():
    notes = []

    def pluck(bar, at, string, fret, duration, velocity):
        pitch = TUNING[string-1]+fret
        when = 4*bar+Fraction(str(at))
        notes.append((when, Note(pitch, Fraction(str(duration)), velocity).param(string=string)))

    # Echo E4 and B3 on adjacent strings. The thumb keeps an alternating pulse.
    for bar, root, fifth, weight in [
        (0, (4, 0), (5, 0), .69), (1, (6, 3), (4, 0), .60),
        (2, (5, 2), (6, 2), .64), (3, (5, 0), (6, 0), .59),
        (4, (6, 0), (5, 2), .50), (5, (6, 3), (5, 0), .62),
        (6, (4, 0), (5, 0), .72),
    ]:
        pluck(bar, 0, *root, 1.72, weight)
        pluck(bar, 2, *fifth, 1.62, weight*.86)

    # at, string, fret, gate, touch
    melody = (
        [(0.024, 1, 0, .66, .76), (.76, 2, 5, .61, .68), (1.51, 1, 2, .91, .79),
         (2.03, 3, 2, .85, .45), (2.75, 2, 3, .64, .70), (3.53, 3, 2, .39, .53)],
        [(.02, 2, 0, .60, .74), (.73, 3, 4, .58, .63), (1.49, 2, 3, .91, .76),
         (2.49, 1, 2, .45, .68), (3.01, 1, 3, .67, .78)],
        [(.02, 1, 2, 1.26, .78), (.49, 3, 2, .86, .51), (1.48, 2, 3, .75, .70),
         (2.48, 3, 4, .40, .65), (3.0, 2, 3, .73, .67)],
        [(.03, 1, 0, .96, .73), (.51, 3, 2, .73, .47), (1.27, 2, 2, .56, .64),
         (2.01, 2, 0, .38, .56), (2.5, 3, 2, 1.13, .59)],
        [(.027, 2, 0, 1.05, .58), (.54, 4, 2, .93, .38), (1.5, 3, 0, .63, .52),
         (2.24, 2, 0, .48, .54), (2.98, 1, 0, .86, .68)],
        [(.021, 1, 3, 1.02, .78), (.51, 3, 0, .77, .44), (1.26, 1, 2, .54, .71),
         (2.03, 1, 0, .57, .70), (2.72, 2, 3, .49, .65), (3.26, 2, 2, .54, .70)],
        [(.018, 2, 5, .55, .81), (.74, 1, 0, .57, .64), (1.49, 1, 2, .61, .82),
         (2.02, 3, 2, .68, .47), (2.26, 1, 5, .71, .86), (3.03, 1, 2, .41, .70),
         (3.51, 1, 0, .44, .60)],
    )
    for bar, group in enumerate(melody):
        for event in group:
            pluck(bar, *event)

    # A slow final arpeggio followed by a suspended note resolving to D.
    for at, string, fret, duration, vel in [
        (0, 4, 0, 3.74, .66), (.08, 3, 2, 3.59, .49), (.16, 2, 3, 1.48, .66),
        (.26, 1, 2, .91, .72), (1.35, 1, 0, .55, .53), (2.01, 2, 3, 1.76, .60),
    ]:
        pluck(7, at, string, fret, duration, vel)
    return place(notes, length=32)


def build(mode='plain', bank=None):
    if mode not in ('plain', 'pooled', 'strings', 'oscillators'):
        raise ValueError('unknown fretboard mode')
    guitar = AcousticGuitar(fretting=True, body_sampling='fixed', damp_replucks=True)
    effects = ()
    if mode != 'plain':
        if not isinstance(bank, SpectralBank) or not bank.string_numbers:
            raise ValueError('set NOTES_FRETBOARD_BANK to a string-labelled SpectralBank')
        if mode == 'oscillators':
            guitar = bank
        else:
            guide = replace(bank, string_mix=0. if mode == 'pooled' else 1.)
            effects = (SpectralGuide(bank=guide),)
    return Song(Track('acoustic', guitar, fx=effects)(part()), bpm=101, key='D major',
                tempo=[(0, 101), (8, 104), (12, 100), (16, 94), (20, 100), (24, 105), (27, 91), (28, 79), (30, 66)],
                seed=271, sample_rate=44100, title='Window Seat', loudness=-23.)


path = os.environ.get('NOTES_FRETBOARD_BANK')
song = build(os.environ.get('NOTES_FRETBOARD_MODE', 'strings' if path else 'plain'),
             build_instrument(json.loads(Path(path).read_text())) if path else None)
