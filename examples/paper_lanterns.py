"""Paper Lanterns, a piano waltz with independent damper timing.

NOTES_PEDAL selects dry, felt, played (default), or study. For the waltz,
NOTES_PIANO_PROFILE optionally supplies an existing numeric VoicedPiano
spec. All versions keep the same key gates, accents, and tempo map.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from notes import Note, Piano, Song, Track, place
from notes.engine import build_instrument


def phrase():
    # The right hand keeps returning to the three-note pickup. Short gates
    # leave room for the pedal changes and the lightly detached answers.
    bars = [
        ((38, 45, 54), [(69, .5), (74, .5), (76, .5), (78, 1.), (76, .5)], .53),
        ((37, 45, 52), [(73, 1.4), (69, .6), (64, 1.)], .46),
        ((35, 42, 50), [(66, .5), (71, .5), (73, .5), (74, 1.5)], .52),
        ((31, 43, 50), [(71, 1.), (69, .5), (67, 1.), (None, .5)], .43),
        ((40, 47, 55), [(71, .5), (76, .5), (78, .5), (79, 1.), (78, .5)], .56),
        ((33, 45, 52), [(76, .75), (73, .25), (69, .5), (76, 1.), (73, .5)], .52),
        ((38, 45, 54), [(74, 2.), (69, .5), (66, .5)], .51),
        ((42, 49, 58), [(70, 1.75), (73, .5), (78, .75)], .48),
        ((35, 47, 54), [(83, 1.), (81, .5), (78, .5), (74, 1.)], .64),
        ((31, 43, 50), [(79, .75), (83, .25), (86, 1.5), (83, .5)], .65),
        ((40, 47, 55), [(88, .75), (86, .25), (83, .5), (79, .5), (76, 1.)], .62),
        ((33, 45, 52), [(81, .5), (85, .5), (88, .5), (93, .5), (88, .5), (85, .5)], .65),
        ((38, 45, 54), [(81, .5), (86, .5), (88, .5), (90, 1.), (88, .5)], .58),
        ((37, 45, 52), [(85, 1.5), (81, .5), (76, 1.)], .51),
        ((31, 43, 50), [(83, .5), (79, .5), (74, 1.), (71, .5), (69, .5)], .47),
        ((38, 45, 54), [(74, 3.)], .38),
    ]
    events = []
    pedal = []
    for bar, (bass, melody, strength) in enumerate(bars):
        start = 3*bar
        # Clear the bass before the next downbeat. The last chord
        # has its own lift. Bars 3, 7, 11 and 15 already lifted early.
        if bar and pedal and pedal[-1][1]:
            pedal.append((start-.24, 0.))
        if bar not in (3, 7):
            pedal.append((start+.096, 1.))
            if bar in (1, 5, 10, 13):
                pedal.append((start+1.91, .52))
            if bar in (2, 6, 11, 14):
                pedal.append((start+2.42, 0.))
        for index, key in enumerate(bass):
            at = (.0, .51, 1.025)[index]
            gate = (.72, .46, .74)[index] if bar != 15 else 2.67-at
            tone = Note(key, gate, strength*(.87, .68, .71)[index]).param(source_gain_db=-14.5)
            events.append((start+at, tone))
        if bar in (3, 7, 15):
            # A quiet octave or fifth above the lower hand.
            events.append((start+1.55, Note(bass[-1]+12, .84, .37).param(source_gain_db=-7.)))
        cursor = Fraction(0)
        for i, (key, span) in enumerate(melody):
            if key is not None:
                dot = (bar in (3, 7) or (span <= .5 and i%2 == 0))
                gate = span*(.53 if dot else .85)
                vel = strength*(1. if i == 0 else .86 if span < .6 else .96)
                if key >= 90:
                    vel *= .84
                lag = .012 if i == 0 else .018 if i%2 else .004
                events.append((start+cursor+Fraction(str(lag)), Note(key, gate, vel)))
            cursor += Fraction(str(span))
        assert cursor == 3
    pedal.append((47.78, 0.))
    return place(events, length=48), tuple(pedal)


def study():
    # Identical keys at identical velocities. Natural key release first,
    # then full pedal, partial lift, and one late catch.
    events = []
    for bar in range(4):
        for beat, key in ((0., 50), (.48, 57), (1., 66), (1.45, 74)):
            events.append((bar*3+beat, Note(key, .12, .64).param(source_gain_db=-12. if key < 60 else 0.)))
    marks = ((3., 1.), (5.45, 0.), (6., .62), (8.45, 0.), (9.21, 1.), (11.45, 0.))
    return Song(Track('piano', Piano(model='hammer_damped', damper_model='felt', ring_method='blocks'),
                      sustain_pedal=marks)(place(events, length=12)),
                bpm=60, meter='3/4', title='Four pedal gestures', key='D major', sample_rate=44100,
                seed=761, loudness=-23.)


def build(mode='played', profile=None):
    if mode == 'study':
        return study()
    if mode not in ('dry', 'felt', 'played'):
        raise ValueError('unknown NOTES_PEDAL mode')
    piano = Piano(model='hammer_damped')
    if profile:
        piano = build_instrument(json.loads(Path(profile).read_text(encoding='utf-8')))
        if not isinstance(piano, Piano):
            raise ValueError('expected a piano spec')
    if mode != 'dry':
        piano = replace(piano, damper_model='felt', undamped_from=89)
    piano = replace(piano, ring_method='blocks')
    music, pedal = phrase()
    staff = Track('piano', piano, sustain_pedal=pedal if mode == 'played' else ())
    tempo = [(0, 86), (6, 90), (9, 83), (12, 91), (18, 88), (21, 80),
             (24, 96), (30, 99), (35, 88), (36, 90), (42, 82), (44, 71), (45, 64)]
    return Song(staff(music), meter='3/4', tempo=tempo, key='D major', seed=761, sample_rate=44100,
                title='Paper Lanterns', loudness=-23.)


song = build(os.environ.get('NOTES_PEDAL', 'played'), os.environ.get('NOTES_PIANO_PROFILE'))
