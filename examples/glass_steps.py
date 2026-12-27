"""Glass Steps. A solo in B minor and a pedal-free register check.

NOTES_GLASS=balanced (concert take), grand (same keys, earlier decay),
original (previous hammer), high or old_high. No reference files needed.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import Note, Piano, Room, Song, Track, place


def instrument(mode):
    if mode in ('original', 'old_high'):
        return Piano(model='hammer_damped', ring_method='blocks', damper_model='felt', undamped_from=89)
    return Piano.grand(register_model='grand' if mode=='grand' else 'balanced')


def isolated(mode):
    # All strikes use the same velocity. No pedal, room or added resonance.
    events = [(Fraction(3*i, 2), Note(p, .89, .64)) for i,p in enumerate((60, 72, 78, 84, 90, 96, 102, 108))]
    return Song(Track('piano', instrument(mode))(place(events)), bpm=70, title='Across the keyboard',
                seed=483, loudness=-24., sample_rate=44100)


def glass(mode):
    events, pedal = [], []

    def strike(bar, offset, pitch, gate, touch, gain=-4.):
        events.append((bar*4+Fraction(str(offset)), Note(pitch, gate, touch).param(source_gain_db=gain)))

    # The upper voice keeps the same falling third, then a step inward.
    opening = [(.04,78,.64,.73),(.77,74,.22,.52),(1.02,73,.42,.58),(1.54,71,1.22,.67),
               (3.,66,.46,.54),(3.48,69,.42,.6)]
    melody = [
        opening,
        [(.035,71,.94,.71),(1.,74,.38,.58),(1.49,78,1.38,.73),(3.27,76,.43,.58)],
        [(.03,74,1.32,.68),(1.54,69,.39,.53),(2.01,66,.68,.6),(2.76,64,.25,.49),(3.03,62,.75,.54)],
        [(.02,64,.65,.6),(.75,69,.76,.61),(1.55,73,1.38,.67),(3.48,76,.4,.61)],
        opening[:-2]+[(2.99,76,.4,.62),(3.52,78,.42,.7)],
        [(.02,79,.73,.77),(.76,78,.25,.59),(1.04,74,.44,.62),(1.51,71,.92,.6),
         (2.54,67,.4,.5),(3.,69,.4,.57),(3.5,71,.41,.61)],
        [(.04,76,1.18,.72),(1.27,74,.23,.55),(1.54,71,.87,.61),(2.51,67,.6,.51),(3.29,64,.59,.53)],
        [(.02,66,1.46,.65),(1.54,70,.46,.55),(2.04,73,1.22,.64)],
        [(.48,83,.49,.59),(1.02,86,.95,.66),(2.5,83,.45,.55),(3.03,79,.68,.51)],
        [(.54,81,.47,.61),(1.,85,.82,.68),(2.48,81,.48,.56),(3.02,76,.85,.53)],
        [(.01,78,.49,.63),(.51,81,.47,.65),(1.,86,.5,.68),(1.54,90,.93,.8),
         (2.52,88,.43,.67),(3.,86,.42,.66),(3.52,81,.39,.6)],
        [(.03,82,.6,.64),(.76,85,.22,.67),(1.,88,.58,.72),(1.76,90,1.12,.8),(3.44,88,.4,.64)],
        [(.03,90,.67,.87),(.77,86,.24,.63),(1.,85,.49,.7),(1.51,83,1.23,.81),
         (3.02,78,.44,.63),(3.51,81,.44,.67)],
        [(.04,83,.84,.74),(.99,86,.4,.58),(1.54,90,.89,.75),(2.53,88,.4,.64),(3.03,86,.8,.58)],
        [(.04,79,.74,.62),(.81,78,.43,.49),(1.26,76,.25,.51),(1.53,71,1.12,.55),(3.,67,.74,.44)],
        [(.03,66,.8,.54),(.99,70,.46,.5),(1.51,73,1.1,.59),(3.02,78,.73,.56)],
        [(.02,78,.69,.6),(.78,74,.24,.44),(1.,73,.42,.47),(1.53,71,2.38,.51)],
        [(.04,66,2.14,.42),(.18,74,2.56,.45),(1.54,83,2.21,.43)],
    ]
    harmony = [
        (47,54,62), (43,50,59), (38,45,54), (45,52,61),
        (47,54,62), (43,50,59), (40,47,55), (42,49,58),
        (43,50,59), (45,52,61), (38,45,54), (42,49,58),
        (35,47,62), (43,50,59), (40,47,55), (42,49,58), (47,54,62), (35,47,59),
    ]
    for bar, ((bass, fifth, third), line) in enumerate(zip(harmony, melody, strict=True)):
        for t,p,g,v in line:
            strike(bar,t,p,g,v,0.)
        weight = (.49 if bar < 4 else .54 if bar < 8 else .44 if bar < 10 else
                  .57 if bar < 12 else .61 if bar < 14 else .46 if bar < 16 else .37)
        strike(bar,0,bass,1.41 if bar!=17 else 3.7,weight)
        if bar in (8,9):
            # Two low answers in contrary motion.
            for j,p in enumerate((third, fifth+12, third+7, fifth+12, third)):
                strike(bar,.24+j*.74,p,.68,.57-.018*j,-1.7)
        elif bar==17:
            strike(bar,.065,fifth,3.54,.36)
            strike(bar,.13,third,3.5,.38)
        else:
            strike(bar,.51,fifth,.88,weight*.83)
            strike(bar,1.045,third,.59,weight*.91)
            if bar not in (7,11,16):
                strike(bar,2.,fifth,1.17,weight*.87)
                strike(bar,2.56,third,.48,weight*.76)
            if 10 <= bar < 14:
                strike(bar,.018,bass+12 if bar!=12 else 42,.45,weight*.72)
                strike(bar,1.563,(57,61,66,62)[bar-10],.52,weight*.83)
        # Clear the pedal for the two high phrases and for the final descent.
        if bar not in (7,10,11,12,13,16):
            pedal.extend([(bar*4+.09, .95),(bar*4+3.83,0.)])
        elif bar in (10,12):
            pedal.extend([(bar*4+.12,.83),(bar*4+1.36,0.)])
    room = Room(size=.4, decay=.64, damp=.57, mix=.1)
    keyboard = Track('piano', instrument(mode), fx=(room,), sustain_pedal=pedal)
    tempo = [(0,103),(8,106),(16,109),(28,98),(32,103),(40,110),(48,113),
             (56,103),(60,96),(64,89),(67,75),(68,67)]
    return Song(keyboard(place(events,length=72)), bpm=103, key='B minor', tempo=tempo,
                sample_rate=44100, seed=483, title='Glass Steps', loudness=-23.)


def build(mode):
    if mode in ('high','old_high'):
        return isolated(mode)
    if mode in ('balanced','grand','original'):
        return glass(mode)
    raise ValueError('unknown NOTES_GLASS version')


song = build(os.environ.get('NOTES_GLASS','balanced'))
