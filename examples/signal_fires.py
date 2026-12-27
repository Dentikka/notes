"""Signal Fires: a rock trio and a matched solo guitar drive test.

Set NOTES_DRIVE to stock, overdrive, crunch or distortion. NOTES_TRIO=1
adds bass and drums. NOTES_COIL=1 selects SingleCoilGuitar in place of
the default waveguide. NOTES_FRET_DAMPING=1 enables the late loss correction.
The amp input level, speaker and score are fixed.
There are no external audio dependencies.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import BassGuitar, ElectricGuitar, Note, PedalDrive, RockKit, SingleCoilGuitar, Song, Track, place
from notes.ir.gm import GM_DRUMS

OPEN = (64, 59, 55, 50, 45, 40)


def six_strings():
    events = []

    def strike(at, string, fret, length, velocity, **params):
        tone = Note(OPEN[string-1]+fret, Fraction(str(length)), velocity)
        events.append((Fraction(str(at)), tone.param(string=string, **params)))

    def chord(at, string, fret, length, velocity, *, up=False):
        for i in range(3):
            offset = Fraction(2-i if up else i, 56)
            strike(Fraction(str(at))+offset, string-i, fret+int(i > 0)*2,
                   Fraction(str(length))-offset, velocity*(1.-i*.075))

    def stop(at, fret, velocity, duration=.31):
        strike(at, 6, fret, duration, velocity, palm_mute=True, mute_decay=1.2,
               mute_loss_tilt=.18, mute_rise=.017)

    # A two-bar hook in G minor. The second answer climbs to D.
    for start in (0, 8, 32):
        chord(start, 6, 3, .81, .78)
        stop(start+1., 3, .56)
        stop(start+1.51, 3, .68)
        chord(start+2., 6, 6, .49, .74)
        chord(start+2.76, 5, 3, .69, .81, up=True)
        stop(start+3.53, 6, .64, .29)
        chord(start+4., 6, 3, 1.22, .79)
        stop(start+5.51, 3, .53)
        if start == 0:
            strike(6., 4, 3, .47, .76)
            strike(6.5, 4, 5, .61, .69, legato=True)
            chord(7.23, 6, 1, .61, .66, up=True)
        else:
            chord(start+6., 5, 3, .6, .68)
            chord(start+6.78, 5, 5, .96, .80, up=True)

    # Let the upper voice stretch out over Eb, F, Gm and D.
    strike(16., 2, 8, 1.36, .76, vibrato=.14, vibrato_delay=.18)
    strike(17.5, 2, 6, .4, .58)
    strike(18., 2, 4, 1.13, .74, vibrato=.11)
    strike(19.25, 3, 5, .65, .64)
    strike(20., 2, 6, .96, .76, slide=-2., slide_time=.085)
    strike(21., 2, 8, .47, .60, legato=True)
    strike(21.5, 2, 10, 1.42, .78, vibrato=.18, vibrato_delay=.28)
    strike(23.25, 1, 8, .62, .70)
    strike(24., 1, 10, 1.89, .85, vibrato=.17, vibrato_delay=.35)
    strike(26., 1, 8, .45, .68)
    strike(26.5, 1, 6, .58, .62, legato=True)
    strike(27.25, 2, 8, .6, .77)
    strike(28., 2, 7, 1.32, .78, vibrato=.11)
    strike(29.5, 2, 5, .41, .61)
    strike(30., 2, 3, 1.36, .71, vibrato=.09)

    chord(40., 5, 6, 1.38, .79)
    chord(41.77, 6, 1, .78, .68, up=True)
    stop(42.76, 1, .64)
    stop(43.27, 1, .71)
    chord(44., 6, 3, 3.5, .84)
    return place(events, length=48)


def rhythm():
    bass, kit = [], []

    def hit(beat, name, velocity, **params):
        tone = Note(GM_DRUMS[name], .0625, velocity).param(sound=name, **params)
        kit.append((Fraction(str(beat)), tone))

    def low(beat, key, gate, vel, style='pick'):
        tone = Note(key, Fraction(str(gate)), vel).param(technique=style)
        bass.append((Fraction(str(beat)), tone))

    for bar, root in enumerate((31, 31, 31, 31, 39, 41, 31, 38, 31, 31, 39, 31)):
        at = 4*bar
        if bar == 11:
            low(at, root, 3.5, .84)
            hit(at, 'kick', .9)
            hit(at, 'open_hat', .72)
            hit(at+2., 'pedal_hat', .66)
            break
        if bar in (0, 2, 8):
            line = [(0., 31, .75), (1., 31, .36), (1.5, 31, .35),
                    (2., 34, .55), (2.75, 36, .65), (3.5, 34, .3)]
            kicks = (0., 1.5, 2.75)
        elif bar in (1, 3, 9):
            line = [(0., 31, 1.28), (1.5, 31, .38), (2., 29 if bar == 1 else 36, .62),
                    (2.77, 31 if bar == 1 else 38, .77)]
            kicks = (0., 2., 2.77)
        elif bar == 10:
            line = [(0., 39, 1.5), (1.75, 29, .72), (2.75, 29, .35), (3.25, 29, .35)]
            kicks = (0., 1.75, 3.25)
        else:
            line = [(0., root, 1.4), (1.5, root+7, .45), (2., root, 1.), (3.25, root+7, .52)]
            kicks = (0., 1.5, 2.)
        for t, key, gate in line:
            low(at+t, key, gate, .78 if t == 0 else .7, 'finger' if 4 <= bar < 8 else 'pick')
        for t in kicks:
            hit(at+t, 'kick', .84 if t == 0 else .73)
        hit(at+1.015, 'snare', .77)
        hit(at+3.015, 'snare', .81)
        if bar in (3, 7, 10):
            for i, name in enumerate(('tom_hi', 'tom_mid', 'tom_lo')):
                hit(at+3.25+i*.25, name, .65+.065*i)
        for i in range(8):
            if bar in (3, 7, 10) and i == 7:
                break
            gap = .81 if i == 7 and bar % 2 == 0 else .14
            hit(at+i*.5, 'open_hat' if gap > .5 else 'hat', .45 if i%2 else .63, hat_openness=gap)
    return place(bass, length=48), place(kit, length=48)


def build(stage='overdrive', trio=False, *, coil=False, fret_damping=0.):
    pedal = None if stage == 'stock' else PedalDrive.preset(stage)
    if coil:
        guitar = SingleCoilGuitar(drive_stage=pedal, fret_damping=fret_damping)
    else:
        guitar = ElectricGuitar(drive_stage=pedal, drive=.65, tone=.5, fretting=True, damp_replucks=True,
                                pickup_position=.06, pickup_q=.7, pickup_width=.04, level=.30)
    music = Track('guitar', guitar)(six_strings())
    if trio:
        low, drums = rhythm()
        kit = RockKit(hat_model='plates', hat_color=.33, resonant_snare=True, wire_brightness=.55)
        music = music | Track('bass', BassGuitar.articulated(), gain=-4.)(low) | Track('kit', kit)(drums)
    return Song(music, bpm=108, seed=271, sample_rate=44100, title='Signal Fires', key='G minor', loudness=-21.)


song = build(os.environ.get('NOTES_DRIVE', 'overdrive'), os.environ.get('NOTES_TRIO') == '1',
             coil=os.environ.get('NOTES_COIL') == '1',
             fret_damping=float(os.environ.get('NOTES_FRET_DAMPING', '0')))
