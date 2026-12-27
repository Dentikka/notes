"""Pinlights. A thumb line and a singing top string on a clean electric guitar.

NOTES_PINLIGHTS=previous for the waveguide mutes, close for the new hand,
or cabinet for the same hand without the low-level stereo return.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import Cabinet, Note, Room, SingleCoilGuitar, Song, Track, place

# Standard tuning, fingerings in string order 1..6.
OPEN = (64, 59, 55, 50, 45, 40)
# Bass string, fret, and the two inner strings (4, 3).
GRIPS = {
    'e': (6, 0, 2, 0), 'C': (5, 3, 2, 0), 'G': (6, 3, 0, 0),
    'D': (5, 5, 4, 2), 'a': (5, 0, 2, 0), 'B': (5, 2, 1, 2),
    'b': (5, 2, 4, 2),
}
CHART = 'eCGe' 'aBeb' 'CaGD' 'eCaB' 'e'
# (eighth, string, fret, length in eighths). Negative strings denote slurs.
CALL = [(1, 2, 0, 1.6), (3, 1, 3, .92), (4, -1, 2, .82), (5, -1, 0, .86)]
TREBLE = [
    CALL, [(0, 2, 3, 2.67), (3, 2, 1, 1.86), (5, 2, 0, .82)],
    [(0, 2, 3, 2.4), (3, 1, 3, 2.75)], [(0, 1, 2, .92), (1, -1, 0, 2.2)],
    [(1, 2, 1, .77), (2, 1, 0, .88), (3, 1, 5, 2.71)],
    [(0, 1, 2, 2.64), (3, 1, 0, .91), (4, 2, 4, 1.68)],
    CALL, [(0, 2, 3, 2.64), (3, 2, 2, .93), (4, -2, 0, 1.63)],
    [(0, 1, 0, 1.85), (2, 1, 3, .87), (3, 1, 7, 2.87)],
    [(0, 1, 5, 2.8), (3, 1, 3, .83), (4, -1, 0, 1.74)],
    [(0, 1, 7, 1.82), (2, 1, 5, .82), (3, -1, 3, 1.67), (5, 1, 0, .85)],
    [(0, 1, 2, 3.46), (4, 2, 3, 1.71)],
    CALL, [(0, 2, 3, 2.68), (3, 2, 1, 1.67), (5, 2, 0, .91)],
    [(0, 1, 0, 2.79), (3, 2, 1, 1.82), (5, 2, 0, .82)],
    [(0, 2, 4, 2.56), (3, 1, 2, 1.7)], [(.19, 1, 0, 5.2)],
]


def build(mode='close'):
    if mode not in ('previous','close','cabinet'):
        raise ValueError('Unknown NOTES_PINLIGHTS mode')
    contact = mode!='previous'
    events=[]

    def put(bar,at,string,fret,size,v,**motion):
        n=Note(OPEN[string-1]+fret,Fraction(str(size))/2,v).param(string=string,**motion)
        events.append((bar*3+Fraction(str(at))/2,n))

    for bar,(letter,line) in enumerate(zip(CHART,TREBLE,strict=True)):
        low,fret,d,g=GRIPS[letter]
        level=.91 if bar<4 else .97 if bar<8 else 1.07 if bar<12 else .94 if bar<14 else .8
        for t,s,p,length in line:
            vol=(.76 if length>=1.5 else .67)*level
            if s<0:
                put(bar,t,-s,p,length,vol,legato=True,source_gain_db=2.7)
            elif length>=2.4 and p>0:
                put(bar,t,s,p,length,vol,vibrato=.067,vibrato_delay=.27)
            else:
                put(bar,t,s,p,length,vol)
        if bar==16:
            put(bar,0,6,0,5.6,.5)
            put(bar,.055,4,2,5.51,.44)
            put(bar,.11,3,0,5.42,.4)
            put(bar,.155,2,0,5.31,.48)
            continue
        def palm(at,string,f,size,vel,pressure,*,i=bar,weight=level):
            control={'palm_pressure':pressure} if contact else {}
            put(i,at,string,f,size,vel*weight,palm_mute=True,pick_hardness=.53,source_gain_db=1.5,**control)
        palm(0,low,fret,1.87,.69,.88)
        palm(2,4,d,.82,.6,1.65)
        if bar not in (3,7,11,15):
            palm(3,low,fret,1.45,.57,1.28)
        if bar not in (11,15):
            palm(4.09,3,g,1.23,.56,1.77)
        if bar in (3,7):
            palm(5,4,d,.75,.49,2.1)

    pickup=SingleCoilGuitar.flatwound(amplified=False,palm_model='contact' if contact else 'waveguide',
                                     pick_hardness=.53)
    effects=(Cabinet(model='combo',room=0.),)
    if mode!='cabinet':
        effects+= (Room.combo_mic(),)
    guitar=Track('electric',pickup,fx=effects)
    return Song(guitar(place(events,length=51)),title='Pinlights',meter='3/4',key='E minor',bpm=87,
                tempo=[(0,87),(9,84),(12,90),(24,94),(33,86),(36,89),(42,84),(45,74),(48,62)],
                sample_rate=44100,seed=720,loudness=-23.)


song=build(os.environ.get('NOTES_PINLIGHTS','close'))
