"""Copper Maple. Mazurka in G minor, violin and piano, 32 bars.

NOTES_MAPLE=duet, solo, bright, auto, classic, stops or old_stops.
No recording, measured impulse response or recorded phase is used.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import Note, Piano, Rest, Room, Song, Track, Violin, cat, place

# Pairs of bars. Each token gives the string, sounding MIDI note and
# duration in eighths. A plus marks the beginning of a new bow.
MELODY = [
    "D62:2 +D70:3 D69:1 D67:3 D65:1 +D63:2",
    "G62:2 +G60:1 G62:1 G63:2 G62:5 G57:1",
    "G58:1 G60:1 +D62:3 D65:1 D63:2 +D67:3 D70:1",
    "D69:3 D67:1 D66:1 D69:1 +D67:5 -:1",
    "A74:2 +A82:3 A81:1 A79:3 A77:1 +A75:2",
    "A74:2 +A72:1 A74:1 A75:2 A74:4 +A70:1 A72:1",
    "A74:1 A75:1 +A77:2 A79:1 A81:1 E82:3 E84:1 +E86:2",
    "E84:2 E82:1 E81:1 E79:2 +E78:4 -:1 D62:1",
    # A softer middle section. The D moves to the G string.
    "G63:3 G62:1 +G60:2 G58:2 +G62:4",
    "D63:1 D65:1 +D67:3 D69:1 D70:4 +D69:1 D67:1",
    "D65:2 +D69:3 D70:1 A72:1 A74:1 +A75:3 A77:1",
    "A79:3 A77:1 A75:1 A74:1 +A72:2 A69:2 D66:2",
    # Return on the A and E strings, with the last note held over the bar.
    "A74:2 +E82:3 E81:1 E79:3 E77:1 +A75:2",
    "A74:1 A75:1 +E77:2 E79:1 E81:1 +E82:2 E86:3 E87:1",
    "E86:2 +E84:1 E82:1 E81:2 E79:2 +E78:2 A74:2",
    "D70:2 D69:1 D67:1 +D62:2 D67:6",
]
# One accent on beat two and a lighter answering accent on three.
PEAK = (.66,.57,.64,.69, .73,.64,.80,.69, .52,.60,.69,.74, .82,.88,.79,.60)
HARMONY = [
    'gm','eb','cm','d', 'bb','cm','d','gm',
    'gm','eb','cm','bb', 'd','gm','cm','d',
    'cm','bb','eb','gm', 'f','cm','eb','d',
    'gm','eb','d','gm', 'f','d','gm','g',
]
# Bass, inner voice, two upper notes. Final major third after the resolution.
CHORDS = {
    'gm':(43,50,58,62), 'eb':(39,51,55,58), 'cm':(36,48,55,63),
    'd':(38,48,54,57),'bb':(41,50,58,62), 'f':(41,48,57,63),
    'g':(43,50,59,62),
}


def melody(fingered):
    phrases=[]
    for i,bar in enumerate(MELODY):
        parts=[]
        beats=Fraction(0)
        for token in bar.split():
            note,number=token.lstrip('+').split(':')
            dur=Fraction(int(number),2)
            if note=='-':
                part=Rest(dur)
            else:
                accent=(.015,.082,-.022)[int(beats%3)]
                vel=PEAK[i]+accent-(.047 if beats.denominator==2 else 0.)
                part=Note(int(note[1:]),dur,vel)
                if fingered:
                    part=part.param(violin_string=note[0])
                if token.startswith('+'):
                    part=part.rebow(brake=.056,recovery=.092,residual_db=-9.5)
            parts.append(part)
            beats+=dur
        assert beats==6
        shape=[(0.,-2.),(.25,2.1),(.48,.45),(.71,1.1),(1.,-2.8)]
        if i in (6,10,11,13):
            shape=[(0.,-2.),(.32,.5),(.79,3.),(1.,.6)]
        if i in (7,15):
            shape=[(0.,1.4),(.36,.1),(.61,-1.7),(1.,-8.)]
        unit=cat(parts).slur(f"verse-{i}",transition=.023,dip_db=2.2,dip_time=.074)
        phrases.append(unit.bow_dynamics(shape))
    return cat(phrases)


def keyboard(room):
    events=[]
    pedal=[]
    for j,chord in enumerate(HARMONY):
        bass,low,mid,high=CHORDS[chord]
        weight=.34+.29*PEAK[j//2]
        def add(offset,pitch,dur,gain,bar=j,vel=weight):
            events.append((bar*3+offset,Note(pitch,dur,vel*gain)))
        if j==31:
            for k,p in enumerate((bass,low,mid,high,67)):
                add(k*.057,p,2.7-.05*k,.85-.072*k)
            continue
        add(.01,bass,1.14,.9)
        if j in (7,15,23):
            add(.49,low,.53,.74)
            add(1.,mid,.63,.95)
            add(1.52,high,.29,.8)
            add(2.,mid,.39,.69)
        elif 16<=j<24:
            add(.52,low,.76,.73)
            add(1.,mid,.86,.92)
            add(1.51,high,.77,.84)
            add(2.04,mid,.39,.67)
            if j%2==0:
                add(2.54,low,.33,.62)
        else:
            if j in (4,8,12,24,26,28):
                add(.495,low,.41,.69)
            add(1.012,mid,.55,1.)
            add(1.034,high,.50,.92)
            if j!=30:
                add(2.,low,.38,.76)
                add(2.014,mid,.39,.72)
            if j in (3,11,25,27):
                add(2.55,high,.27,.68)
        if j%4!=3:
            pedal.extend([(3*j+.07,.75),(3*j+1.79,0.)])
    return Track('piano',Piano.grand(register_model="balanced"),fx=(room,),pan=.17,
                 gain=12.,sustain_pedal=pedal)(place(events,length=96))


def stops(old):
    # Same pitch, touch, articulation and fixed noise seed across each group.
    model=Violin if old else Violin.concert
    v=model(vibrato=0.,bow_noise_seed=123,bow_grain=0.)
    notes=[]
    for pitch,choices in ((62,'GD'),(69,'GDA'),(76,'DAE')):
        for name in choices:
            item=Note(pitch,1.51,.65)
            notes.extend((item if old else item.param(violin_string=name),Rest(.59)))
    return Song(Track('violin',v)(cat(notes)),bpm=60,seed=421,sample_rate=44100,
                title='Three unisons',loudness=-23.)


def build(mode):
    if mode in ('stops','old_stops'):
        return stops(mode=='old_stops')
    if mode not in ('duet','solo','bright','auto','classic'):
        raise ValueError('unknown NOTES_MAPLE mode')
    room=Room(size=.47,mix=.135,decay=.78,damp=.56)
    model=Violin if mode=='classic' else Violin.concert
    source=model(attack=.052,release=.255,vibrato=.133,vibrato_rate=5.47,violin_color=float(mode=='bright'),
                 vibrato_profile=((0.,.04,.92),(.12,.83,1.),(.38,1.19,1.03),(.8,.92,1.),(1.,.55,.93)))
    full=mode=='duet'
    high=Track('violin',source,fx=(room,) if full else (),pan=-.12 if full else 0.,
               gain=-3.)(melody(mode in ('duet','solo','bright')))
    tempo=[(0,104),(6,108),(18,113),(21,101),(24,112),(36,120),(42,106),(45,88),
           (48,96),(54,101),(60,110),(66,116),(69,108),(72,114),(78,121),(84,114),
           (87,108),(90,94),(92,83),(93,70)]
    return Song(high|keyboard(room) if full else high, bpm=104,tempo=tempo, key='G minor',
                meter='3/4',sample_rate=44100,seed=272,title='Copper Maple',loudness=-22.)


song=build(os.environ.get("NOTES_MAPLE","duet"))
