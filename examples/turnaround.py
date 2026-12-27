"""Turnaround. An original bass feature with an optional drum accompaniment.

NOTES_BASS_MODE=common keeps the new DI but plays everything with fingers.
The default changes technique. NOTES_BASS_DRUMS=1 adds the kit.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import BassGuitar, Note, RockKit, Song, Track, place
from notes.ir.gm import GM_DRUMS

OPEN = (43, 38, 33, 28)


def bassline(mixed):
    notes = []

    def strike(bar, beat, string, fret, gate, touch, style='finger', *, slide=0., legato=False):
        note = Note(OPEN[string-1]+fret, Fraction(str(gate)), touch)
        note = note.param(string=string, technique=style if mixed else 'finger', legato=legato)
        if slide:
            note = note.slide(slide, .06)
        notes.append((4*bar+Fraction(str(beat)), note))

    # Identical A-minor call and reply, changing only the right hand.
    call = [(0., 3, 0, .66, .84), (.76, 3, 0, .21, .53), (1.02, 2, 2, .40, .71),
            (1.52, 2, 5, .38, .68), (2., 1, 2, .71, .76), (2.79, 2, 5, .24, .52),
            (3.26, 2, 2, .53, .69), (3.81, 3, 3, .17, .52),
            (4., 4, 3, .85, .80), (5.02, 3, 5, .43, .69), (5.77, 3, 3, .37, .66),
            (6.25, 3, 2, .43, .65), (6.76, 4, 3, .19, .47), (7.02, 4, 0, .58, .77)]
    for bar, style in ((0, 'finger'), (2, 'pick')):
        for args in call:
            strike(bar, *args, style)

    # Damp short offbeats, then answer the low strings in octaves.
    for bar, root in ((4, 1), (5, 3), (6, 5), (7, 3)):
        low = 'mute' if bar < 6 else 'thumb'
        high = 'finger' if bar < 6 else 'pop'
        strike(bar, 0, 4, root, .45, .79, low)
        strike(bar, .52, 4, root, .17, .47, 'mute')
        strike(bar, .78, 2, root+2, .45, .68, high)
        strike(bar, 1.53, 4, root, .37, .69, low)
        strike(bar, 2, 3, root+2, .39, .70, low)
        strike(bar, 2.53, 2, root+2, .22, .58, high)
        if bar in (4, 6):
            strike(bar, 2.81, 4, root, .18, .48, 'mute')
            strike(bar, 3.25, 2, root+2, .49, .72, high)
        else:
            strike(bar, 3., 3, root, .36, .64, 'finger')
            strike(bar, 3.52, 3, root+2, .39, .68, 'finger', legato=True)

    # A two-bar, more connected answer above the first riff.
    strike(8, 0, 3, 3, .87, .73)
    strike(8, 1., 2, 5, .73, .63)
    strike(8, 1.77, 2, 7, .77, .70, legato=True)
    strike(8, 2.55, 1, 5, 1.35, .76, slide=-2.)
    strike(9, 0, 3, 2, .82, .71)
    strike(9, 1., 2, 4, .44, .60)
    strike(9, 1.49, 2, 6, .48, .67, legato=True)
    strike(9, 2., 2, 9, .91, .74, slide=-1.)
    strike(9, 3.25, 4, 0, .46, .78, 'thumb')

    for at, string, fret, gate, vel, style in [
        (0., 4, 5, .66, .82, 'thumb'), (.76, 4, 5, .18, .41, 'mute'),
        (1., 2, 7, .36, .70, 'pop'), (1.53, 2, 5, .37, .62, 'pop'),
        (2., 3, 7, .42, .75, 'thumb'), (2.76, 2, 5, .19, .55, 'pop'),
        (3., 3, 3, .35, .68, 'thumb'), (3.54, 4, 3, .35, .64, 'thumb'),
        (4., 3, 0, .87, .82, 'finger'), (5.03, 1, 2, .54, .69, 'pop'),
        (5.77, 4, 0, .19, .44, 'mute'), (6., 4, 5, 1.78, .81, 'thumb'),
    ]:
        strike(10, at, string, fret, gate, vel, style)
    return place(notes, length=48)


def groove():
    hits = []

    def tap(bar, at, sound, strength, **params):
        hit = Note(GM_DRUMS[sound], .0625, strength).param(sound=sound, **params)
        hits.append((4*bar+Fraction(str(at)), hit))

    for bar in range(12):
        if bar == 11:
            tap(bar, 0, 'kick', .8)
            tap(bar, 0, 'hat', .53)
            tap(bar, 1.015, 'snare', .67)
            tap(bar, 2, 'kick', .83)
            tap(bar, 2, 'open_hat', .65)
            tap(bar, 3.5, 'pedal_hat', .56)
            continue
        kicks = ((0., 1.5, 2.), (0., 1.75, 3.))[bar % 2]
        if 4 <= bar < 8:
            kicks = (0., 1.5, 2.75)
        for t in kicks:
            tap(bar, t, 'kick', .78 if not t else .63)
        for t in (1.02, 3.015):
            tap(bar, t, 'rim' if bar in (8, 9) else 'snare', .73 if t > 3 else .66)
        if bar in (1, 3, 5, 7):
            tap(bar, 2.71, 'snare', .34)
        for i in range(8):
            gap = .68 if i == 7 and bar % 2 else .06 if bar < 6 else .14
            tap(bar, i*.5+.014*(i%2), 'open_hat' if gap > .5 else 'hat',
                .46 if i%2 else .61, hat_openness=gap)
    return place(hits, length=48)


def build(mode='mixed', drums=False):
    if mode not in ('common', 'mixed'):
        raise ValueError('unknown bass mode')
    bass = Track('bass', BassGuitar.articulated())(bassline(mode == 'mixed'))
    if drums:
        kit = RockKit(hat_model='plates', hat_color=.36, resonant_snare=True, wire_brightness=.48, rimshot=.16)
        bass = bass | Track('drums', kit, gain=-3.)(groove())
    return Song(bass, bpm=106, loudness=-21, sample_rate=44100, seed=271, title='Turnaround', key='A minor')


song = build(os.environ.get('NOTES_BASS_MODE', 'mixed'), os.environ.get('NOTES_BASS_DRUMS') == '1')
