"""Brake Lights, a bass and cymbal feature. No external sound sources.

Set NOTES_BEAT to legacy, bronze or focused for the same short ride and crash
passage. The default band arrangement uses bell, bow, hand grabs and
china. NOTES_BEAT=drums removes the bass from the full arrangement.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import BassGuitar, Note, RockKit, Song, Track, place
from notes.ir import GM_DRUMS


def kit_part(short):
    strokes = []

    def hit(bar, beat, name, velocity, duration=.0625, **params):
        tone = Note(GM_DRUMS[name], Fraction(str(duration)), velocity).param(sound=name, **params)
        strokes.append((4*bar+Fraction(str(beat)), tone))

    if short:
        # Same MIDI, including soft and loud accents and the space between hits.
        for at, level in [(0, .56), (2., .77), (2.53, .41), (3.53, .63)]:
            hit(0, at, 'ride', level)
        hit(1, 0., 'ride', .84)
        hit(1, 1.52, 'ride', .51)
        hit(1, 2.76, 'ride', .72)
        hit(2, 0., 'crash', .62)
        hit(3, 1.5, 'crash', .86)
        return place(strokes, length=20)

    # Move the stick inward on the same ride, catch the last accent.
    hit(0, 0., 'ride', .69)
    hit(0, 1.52, 'ride', .54, ride_position=.55)
    hit(0, 2.02, 'ride_bell', .72)
    hit(0, 3.03, 'ride', .44, ride_position=.26)
    hit(1, 0., 'ride_bell', .76)
    hit(1, .53, 'ride', .52)
    hit(1, 1.52, 'ride', .64, ride_position=.66)
    hit(1, 2., 'ride_bell', .83, .56, cymbal_choke=True)
    hit(1, 3.52, 'pedal_hat', .52)
    hit(1, 3.77, 'snare', .36)

    for bar in range(2, 14):
        back = bar in (6, 7, 8, 9)
        weight = (.95, .90, 1., .96, .72, .78, .85, .91, 1., .96, 1., 1.)[bar-2]
        kicks = (0., .76, 2., 2.76) if bar % 2 == 0 else (0., 1.52, 2.52)
        if back:
            kicks = (0., 1.76, 3.52) if bar%2 == 0 else (0., .75, 2.52)
        for i, t in enumerate(kicks):
            hit(bar, t, 'kick', weight*(.88 if i == 0 else .78))

        if back:
            hit(bar, 2.021, 'snare', .86*weight)
            hit(bar, 1.27, 'snare', .38)
            hit(bar, 3.27, 'snare', .35)
            for i, vel in enumerate((.62, .46, .71, .47, .58, .48, .73, .55)):
                gap = .72 if i == 7 and bar%2 else (.10+.06*(bar-6))
                hit(bar, i*.5+.019*(i%2), 'hat', vel*weight, hat_openness=gap)
            if bar in (7, 9):
                hit(bar, 3.78, 'pedal_hat', .62)
            continue

        hit(bar, 1.019, 'snare', .78*weight)
        hit(bar, 3.014, 'snare', .86*weight)
        hit(bar, 1.775 if bar%2 else 2.26, 'snare', .33)
        if bar in (2, 10):
            hit(bar, 0, 'crash', .77 if bar == 2 else .85)
        if bar in (5, 13):
            hit(bar, 2.52, 'china', .76, .52, cymbal_choke=True)
            for i, name in enumerate(('tom_hi', 'tom_mid', 'tom_lo')):
                hit(bar, 3.26+i*.25, name, .65+i*.075)
        for i, (t, vel) in enumerate(((0., .78), (.535, .47), (1.01, .62), (1.52, .68),
                                      (2., .72), (2.535, .51), (3., .63), (3.76, .46))):
            if (i == 0 and bar in (2, 10)) or (bar in (5, 13) and i >= 5):
                continue
            bell = i in ((0, 3, 6) if bar%2 else (1, 4))
            if bar == 13 and i == 4:
                hit(bar, t, 'ride', weight*vel, .42, cymbal_choke=True)
            elif bell and bar >= 10:
                hit(bar, t, 'ride_bell', min(.93, vel*1.12))
            else:
                hit(bar, t, 'ride', weight*vel, ride_position=.68 if bell else 1.)

    # Leave space for the bass turnaround. Stop the last crash by hand.
    for i, t in enumerate((0., .76, 1.5)):
        hit(14, t, 'kick', .85)
        hit(14, t, 'china' if i == 1 else 'crash', .72+i*.06, .38, cymbal_choke=True)
    for i, name in enumerate(('snare', 'tom_hi', 'tom_mid', 'tom_lo', 'snare')):
        hit(14, 2.25+i*.32, name, .56+.07*i)
    hit(15, 0, 'kick', .93)
    hit(15, 0, 'crash', .89, 2.05, cymbal_choke=True)
    hit(15, 2.05, 'pedal_hat', .52)
    return place(strokes, length=64)


def bass_part():
    notes = []

    def sound(bar, t, pitch, length, velocity, technique='finger'):
        tone = Note(pitch, Fraction(str(length)), velocity).param(technique=technique)
        notes.append((4*bar+Fraction(str(t)), tone))

    for bar in (2, 4, 10, 12):
        base = 33 if bar in (2, 10) else 38
        mode = 'thumb' if bar >= 10 else 'finger'
        sound(bar, 0, base, .58, .84, mode)
        sound(bar, .76, base, .19, .64, 'mute')
        sound(bar, 1.53, base+12, .30, .65, 'pop' if bar >= 10 else 'finger')
        sound(bar, 2, base+7, .49, .74)
        sound(bar, 2.76, base+10, .45, .78)
        sound(bar, 3.52, base+7, .39, .62)
        sound(bar+1, 0, base, 1.27, .82, mode)
        sound(bar+1, 1.53, base+3 if base == 33 else base+4, .45, .64)
        sound(bar+1, 2.52, base+7, .47, .77)
        if base == 33:
            sound(bar+1, 3.27, 36, .34, .57)
            sound(bar+1, 3.76, 37, .22, .62)
    for bar, base in ((6, 29), (7, 31), (8, 33), (9, 28)):
        sound(bar, 0., base, 1.42, .67)
        sound(bar, 1.76, base+7, .58, .57)
        sound(bar, 2.52, base+12, .84, .64)
        sound(bar, 3.52, (31, 32, 31, 32)[bar-6], .41, .61)
    for t, pitch in ((0., 36), (.76, 38), (1.5, 40)):
        sound(14, t, pitch, .39, .8, 'pick')
    sound(14, 2.34, 43, .48, .62)
    sound(14, 3., 40, .37, .66)
    sound(14, 3.56, 36, .34, .61)
    sound(15, 0., 33, 2.08, .89, 'pick')
    return place(notes, length=64)


def build(mode='band'):
    if mode not in ('legacy', 'bronze', 'focused', 'drums', 'band'):
        raise ValueError('unknown NOTES_BEAT')
    short = mode in ('legacy', 'bronze', 'focused')
    kit = RockKit(cymbal_model='legacy' if mode == 'legacy' else 'bronze', hat_model='plates',
                  cymbal_focus=float(mode == 'focused'),
                  hat_color=.38, resonant_snare=True, wire_brightness=.51, rimshot=.17, wire_tau=.085)
    part = Track('kit', kit)(kit_part(short))
    if mode == 'band':
        part = part | Track('bass', BassGuitar.articulated(tone=.54), gain=-.5)(bass_part())
    return Song(part, bpm=112, seed=334, sample_rate=44100, key='A minor',
                title='Brake Lights', loudness=-22. if short else -20.)


song = build(os.environ.get('NOTES_BEAT', 'band'))
