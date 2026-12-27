"""Cinder Quay. Piano and distorted guitar pass a four-note idea back and forth.

NOTES_QUAY=band, rodent or legacy. The last two isolate the same
electric guitar, changing only the pedal. All instruments are procedural.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import BassGuitar, Note, PedalDrive, Piano, RockKit, Room, SingleCoilGuitar, Song, Track, place, strum
from notes.ir.gm import GM_DRUMS

# G minor. Keys move to the foreground while the strings play shorter chords.
HARMONY = (
    (43, 58, 62, 69), (39, 55, 62, 67), (46, 53, 62, 65), (41, 57, 60, 67),
    (43, 58, 62, 69), (38, 57, 62, 65), (39, 55, 58, 65), (41, 57, 60, 65),
    (39, 55, 58, 67), (41, 57, 60, 69), (43, 58, 62, 67), (38, 54, 60, 66),
    (43, 58, 62, 69), (39, 55, 62, 67), (36, 55, 60, 63), (38, 54, 60, 66),
    (43, 55, 58, 62),
)
OPEN = (64, 59, 55, 50, 45, 40)


def melody():
    notes = []

    def strike(t, pitch, length, velocity, string=2, **params):
        assert 0 <= pitch-OPEN[string-1] <= 18
        tone = Note(pitch, length, velocity).param(string=string, **params)
        notes.append((Fraction(str(t)), tone))

    def call(bar, level):
        t = 4*bar
        strike(t+.49, 67, .69, .74*level, slide=-2., slide_time=.085)
        strike(t+1.23, 69, .24, .69*level, legato=True)
        strike(t+1.5, 70, .93, .78*level, vibrato=.065)
        strike(t+2.52, 74, 1.34, .86*level, 1, vibrato=.13, vibrato_delay=.29)

    call(0, .85)
    strike(4.02, 72, .87, .68, 1)
    strike(5., 70, .46, .71, 1, legato=True)
    strike(5.5, 67, 1.76, .77, vibrato=.095)
    strike(8.52, 65, .71, .65)
    strike(9.26, 67, .2, .68, legato=True)
    strike(9.51, 70, 1.12, .78, slide=-1.)
    strike(10.73, 72, 1.19, .8, bend=2., bend_time=.32)
    strike(12.04, 72, 1.3, .72, 1, vibrato=.08)
    strike(13.5, 69, .42, .65)
    strike(14., 65, 1.19, .7, vibrato=.07)

    # Short, staggered fifths below the piano. Release before each answer.
    for j, shape in enumerate(((3, 5, 5), (None, 5, 7, 7), (None, 6, 8, 8), (None, 8, 10, 10))):
        root = 6 if j == 0 else 5
        voicing = tuple(shape)+(None,)*(6-len(shape))
        t = 16+4*j
        for offset, gate, vel, width in [(0, .95, .82, .045), (1.51, .38, .69, .028), (2., .77, .77, .038)]:
            notes.append((t+offset, strum(voicing, gate, vel=vel, spread=width,
                                          direction='up' if offset == 1.51 else 'down')))
        if j != 3:
            strike(t+3.46, OPEN[root-1]+shape[6-root], .29, .59, root, palm_mute=True,
                   mute_decay=1.08, mute_rise=.009)
    # A wider answer. A held bend resolves to the same note on a different string.
    strike(31.55, 70, .4, .71)
    strike(32., 75, 1.34, .82, 1, slide=-3., slide_time=.095)
    strike(33.49, 74, .49, .72, 1)
    strike(34., 70, .76, .78)
    strike(34.85, 67, .97, .73, vibrato=.1)
    strike(36., 72, .9, .8, 1)
    strike(37., 74, .45, .76, 1, legato=True)
    strike(37.5, 75, .41, .81, 1)
    strike(38., 77, 1.85, .86, 1, bend=2., bend_time=.43, vibrato=.095, vibrato_delay=.49)
    strike(40., 79, .93, .85, 1)
    strike(41., 77, .49, .74, 1, legato=True)
    strike(41.55, 74, 1.19, .81, 1, vibrato=.11)
    strike(42.97, 70, .83, .72)
    strike(44., 69, .73, .74)
    strike(44.77, 67, .48, .70, legato=True)
    strike(45.29, 66, 1.65, .77, vibrato=.08)
    call(12, 1.)
    strike(52., 75, 1.05, .86, 1)
    strike(53.21, 74, .28, .71, 1, legato=True)
    strike(53.52, 70, 1.84, .77, vibrato=.1)
    strike(56.48, 67, .73, .68)
    strike(57.25, 70, .25, .71)
    strike(57.53, 72, 1.13, .78, slide=-2.)
    strike(58.78, 75, 1.07, .81, 1)
    strike(60., 74, .98, .78, 1)
    strike(61.08, 69, .49, .64)
    strike(61.64, 66, 1.31, .75, vibrato=.09)
    strike(64., 67, 3.42, .72, vibrato=.11, vibrato_delay=.42)
    return place(notes, length=68)


def keys():
    events, pedal = [], []
    for i, (root, a, b, top) in enumerate(HARMONY):
        t = i*4
        if i < 4 or i >= 14:
            events.append((t, Note(root, 2.92, .48)))
        if 4 <= i < 8:
            contour = [(0., a, .51), (.47, b, .48), (.98, top, .68),
                       (2.49, b+12, .72), (3.03, top, .57)]
            if i == 7:
                contour = [(0., a, .55), (.49, b, .58), (1., top, .69), (2.46, 69, .75), (2.98, 72, .65)]
        else:
            contour = [(0.017, a, .44), (.048, b, .47)]
            if i in (0, 1, 2, 12, 13):
                contour.append((3.47, top, .44))
            if i == 16:
                contour.append((.18, top+12, .51))
        for beat, pitch, strength in contour:
            dur = min(3.82-beat, .47 if 4 <= i < 8 else 1.46)
            events.append((t+beat, Note(pitch, dur, strength)))
        pedal.extend(((t+.07, .9), (t+3.85, 0.)))
    piano = Piano(model='hammer_damped', ring_method='blocks', damper_model='felt',
                  undamped_from=89, sympathetic=.35, resonance_diffusion=1.)
    return Track('keys', piano, sustain_pedal=pedal, pan=-.17, gain=16.5)(place(events, length=68))


def groove():
    low, kit = [], []

    def hit(t, name, strength, **params):
        kit.append((t, Note(GM_DRUMS[name], .0625, strength).param(sound=name, **params)))

    for j, sound in enumerate(('tom_hi', 'tom_mid', 'tom_lo')):
        hit(14.98+j*.25, sound, .51+.075*j)
    for i in range(4,17):
        t = 4*i
        root = HARMONY[i][0]-12
        if root < 30:
            root += 12
        if i == 16:
            bassline = [(0, root, 3.1)]
        elif i < 8:
            bassline = [(0, root, 1.36), (1.52, root+7, .35), (2, root, .91), (3.47, root, .29)]
        else:
            bassline = [(0, root, 1.93), (2., root+7, .76), (3.21, root, .61)]
        for beat, pitch, gate in bassline:
            low.append((t+beat, Note(pitch, gate, .73 if not beat else .6).param(technique='finger')))
        hit(t, 'kick', .85)
        if i in (4,8,12,16):
            hit(t, 'crash', .56)
        if i == 16:
            break
        hit(t+1.52 if i < 8 else t+2.48, 'kick', .7)
        hit(t+2.01, 'snare', .79)
        for j in range(8):
            if (not j and i in (4,8,12)) or (i in (7,11,15) and j > 5):
                continue
            hit(t+j*.5, 'hat', .4 if j%2 else .56, hat_openness=.27 if j == 7 else .11)
        if i in (7,11,15):
            hit(t+3.01, 'tom_mid', .68)
            hit(t+3.49, 'tom_lo', .75)
    bass = Track('bass', BassGuitar.articulated(tone=.59), gain=-3.5)
    drums = Track('kit', RockKit(hat_model='plates', cymbal_model='bronze',
                                resonant_snare=True, wire_brightness=.51), gain=-3.)
    return bass(place(low)) | drums(place(kit))


def build(mode='band'):
    if mode not in ('band','legacy','rodent'):
        raise ValueError('unknown NOTES_QUAY mode')
    pedal = PedalDrive.preset('distortion') if mode == 'legacy' else PedalDrive.rodent(.72, .67)
    lead = SingleCoilGuitar.flatwound(drive_stage=pedal, pick_hardness=.61, tone=.41)
    electric = Track('electric', lead, fx=(Room(size=.6, decay=.71, damp=.57, mix=.18),))(melody())
    music = electric | keys() | groove() if mode == 'band' else electric
    return Song(music, bpm=100, tempo=[(0, 96), (12, 92), (16, 103), (32, 105),
                                      (48, 101), (60, 94), (63, 83), (64, 71)],
                key='G minor', seed=627, sample_rate=44100, title='Cinder Quay', loudness=-22.)


song = build(os.environ.get('NOTES_QUAY', 'band'))
