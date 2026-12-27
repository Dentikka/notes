"""Switchyard. A shuffle for guitar, finger bass and drums.

Set NOTES_SWITCHYARD to band, flat or stock. Both isolated guitars share
the same MIDI and pedal. Input levels are matched before distortion.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import EQ, BassGuitar, CoilResponse, Note, PedalDrive, RockKit, Room, SingleCoilGuitar, Song, Track, place
from notes.ir.gm import GM_DRUMS

TUNING = (64, 59, 55, 50, 45, 40)
# All offsets in the charts below count eighth-note triplets.
E, G, A, B, D = (6, 0), (6, 3), (6, 5), (5, 2), (5, 5)


def guitar_part():
    notes = []

    def pick(at, string, fret, ticks, vel, **params):
        tone = Note(TUNING[string-1]+fret, Fraction(str(ticks))/3, vel).param(string=string, **params)
        notes.append((Fraction(str(at))/3, tone))

    def chord(at, shape, ticks, vel, up=False):
        root, fret = shape
        for j in range(3):
            offset = Fraction(2-j if up else j, 19)
            pick(at+offset, root-j, fret+2*bool(j), Fraction(str(ticks))-offset, vel*(1.-.065*j))

    def mute(at, fret, vel):
        pick(at, 6, fret, .82, vel, palm_mute=True, mute_decay=1.13, mute_rise=.009)

    def hook(bar, shape, lift):
        start = bar*12
        chord(start, shape, 1.65, .86*lift)
        mute(start+2, shape[1], .61*lift)
        mute(start+3, shape[1], .69*lift)
        # A clipped minor third slides up to the fourth.
        pick(start+5, 4, shape[1]+5, .92, .76*lift)
        pick(start+6, 4, shape[1]+7, 1.68, .84*lift, slide=-2., slide_time=.055, legato=True)
        chord(start+8, shape, 1.38, .79*lift, up=True)
        mute(start+10, shape[1], .58*lift)
        mute(start+11, shape[1], .67*lift)

    for bar, root, strength in [(0, E, .94), (2, E, 1.), (4, A, .95), (6, E, 1.01),
                                (12, E, 1.04), (14, E, 1.)]:
        hook(bar, root, strength)
    for bar in (1, 5, 13):
        t = 12*bar
        shape = A if bar == 5 else E
        chord(t, shape, 2.67, .82)
        pick(t+3, 5, shape[1]+2, 1.7, .74)
        pick(t+5, 5, shape[1]+4, .87, .83, legato=True)
        chord(t+6, D if bar != 5 else G, 1.63, .80)
        chord(t+8, A, 2.7, .85, up=True)
    for bar in (3, 7):
        t = bar*12
        chord(t, G, 2.7, .83)
        chord(t+3, A, 2.68, .86)
        chord(t+6, E if bar == 3 else B, 2.14, .91)
        if bar == 7:
            pick(t+10, 3, 7, .8, .70)
            pick(t+11, 3, 9, .92, .78, legato=True)
    # The upper voice echoes the two-note slide from the hook.
    for beat, string, fret, gate, vel, options in [
        (0, 2, 8, 2.74, .83, dict(bend=1., bend_time=.16)),
        (3, 2, 10, 2.75, .86, dict(vibrato=.12)),
        (6, 1, 7, 1.8, .74, {}), (8, 2, 10, .9, .73, {}), (9, 2, 8, 2.42, .78, dict(legato=True)),
        (12, 3, 9, 2.8, .83, {}), (15, 3, 7, 1.7, .75, {}), (17, 3, 9, .96, .79, dict(legato=True)),
        (18, 2, 10, 4.65, .85, dict(bend=2., bend_time=.19, vibrato=.11, vibrato_delay=.29)),
        (24, 1, 10, 1.82, .79, {}), (26, 1, 12, 2.78, .87, dict(slide=-2., slide_time=.072)),
        (29, 1, 10, .94, .71, dict(legato=True)), (30, 2, 12, 1.87, .79, {}),
        (32, 2, 10, 1., .73, {}), (33, 2, 8, 2.78, .81, dict(legato=True)),
        (36, 3, 8, 2.86, .8, dict(slide=-1.)), (39, 3, 11, 1.67, .84, {}),
        (41, 2, 10, .89, .78, {}), (42, 2, 12, 2.4, .86, dict(vibrato=.12)),
    ]:
        pick(96+beat, string, fret, gate, vel, source_gain_db=1.6, **options)
    for beat, shape, ticks in [(180, G, 1.8), (182, A, 2.4), (186, D, 1.7), (188, B, 1.72), (192, E, 11.6)]:
        chord(beat, shape, ticks, .88, up=beat in (182, 188))
    return place(notes, length=68)


def rhythm():
    bass, drums = [], []

    def hit(t, name, vel, **params):
        tone = Note(GM_DRUMS[name], .0625, vel).param(sound=name, **params)
        drums.append((Fraction(str(t))/3, tone))

    for bar in range(1, 17):
        start = 12*bar
        if bar == 1:
            for i, drum in enumerate(('snare', 'tom_hi', 'tom_mid', 'tom_lo')):
                hit(start+8+i, drum, .54+i*.085)
            continue
        if bar in (2, 4, 6, 12, 14):
            root = 33 if bar == 4 else 28
            line = [(0, root, 1.8), (2, root, .82), (3, root+7, 1.72), (5, root+10, .93),
                    (6, root+12, 1.8), (8, root, 1.75), (10, root, .83), (11, root+2, .8)]
            kicks = [0, 2, 6, 8]
        elif bar in (3, 7):
            line = [(0, 31, 2.72), (3, 33, 2.65), (6, 28 if bar == 3 else 35, 2.0)]
            kicks = [0, 3, 6]
        elif bar in (5, 13):
            line = [(0, 33 if bar == 5 else 28, 2.6), (3, 35, 2.41),
                    (6, 31 if bar == 5 else 38, 1.8), (8, 33, 2.75)]
            kicks = [0, 5, 6, 8]
        elif bar == 15:
            line = [(0, 31, 1.8), (2, 33, 2.42), (6, 38, 1.65), (8, 35, 1.8)]
            kicks = [0, 2, 6, 8]
        elif bar == 16:
            line, kicks = [(0, 28, 10.9)], [0]
        else:
            root = [33, 33, 28, 35][bar-8]
            line = [(0, root, 2.8), (3, root+7, 1.75), (5, root+7, .86), (6, root+12, 2.6),
                    (9, root+7, 1.62), (11, root+5, .9)]
            kicks = [0, 5, 6]
        for t, pitch, length in line:
            v = .81 if t in (0, 6) else .68 if t%3 else .73
            tone = Note(pitch, Fraction(str(length))/3, v)
            bass.append((Fraction(start+t, 3), tone.param(technique='finger' if 8 <= bar < 12 else 'pick')))
        for t in kicks:
            hit(start+t, 'kick', .9 if t%3 == 0 else .74)
        if bar in (2, 8, 12, 16):
            hit(start, 'crash', .62 if bar != 16 else .73)
        if bar == 16:
            break
        hit(start+3.04, 'snare', .82)
        if bar not in (3, 7, 11, 15):
            hit(start+9.04, 'snare', .86)
        else:
            for j, drum in enumerate(('snare', 'tom_mid', 'tom_lo')):
                hit(start+9+j, drum, .66+.07*j)
        for t in (0, 2, 3, 5, 6, 8, 9, 11):
            if (not t and bar in (2, 8, 12)) or (t >= 9 and bar in (3, 7, 11, 15)):
                continue
            if 8 <= bar < 12:
                hit(start+t, 'ride', .60 if t%3 == 0 else .42, ride_position=.52)
            else:
                hit(start+t, 'hat', .61 if t%3 == 0 else .4, hat_openness=.38 if t == 11 else .12)
    return place(bass, length=68), place(drums, length=68)


def guitar(stock=False, amplified=True):
    stage = PedalDrive.preset('crunch', gain_db=42., trim_db=-18.)
    common = dict(drive_stage=stage, amplified=amplified, tone=.38, pick_hardness=.67)
    if stock:
        return SingleCoilGuitar(**common, level=.03925561, response=CoilResponse.preset('egfx'), fret_damping=1.)
    return SingleCoilGuitar.flatwound(**common)


def build(mode='band', amplified=True):
    if mode not in ('band', 'flat', 'stock'):
        raise ValueError('unknown NOTES_SWITCHYARD version')
    fx = (Room(size=.47, decay=.48, damp=.57, mix=.115),) if amplified else ()
    if mode == 'band' and amplified:
        fx = (*fx, EQ(low=-3.6, low_freq=230., mid=2.5, mid_freq=1060., mid_q=.85, high=-1.65, high_freq=3100.))
    lead = Track('electric', guitar(mode == 'stock', amplified), fx=fx, gain=.8 if mode == 'band' else 0.)
    music = lead(guitar_part())
    if mode == 'band':
        low, drums = rhythm()
        kit = RockKit(hat_model='plates', hat_color=.31, cymbal_model='bronze',
                      resonant_snare=True, wire_brightness=.51)
        music = music | Track('bass', BassGuitar.articulated(), gain=-4.6)(low) | Track('kit', kit, gain=-1.8)(drums)
    return Song(music, bpm=106, tempo=[(0, 106), (8, 109), (32, 111), (48, 109), (60, 106), (64, 89)],
                key='E minor', seed=919, sample_rate=44100, title='Switchyard',
                loudness=-22. if amplified else None)


song = build(os.environ.get('NOTES_SWITCHYARD', 'band'))
