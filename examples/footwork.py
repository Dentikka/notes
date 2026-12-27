"""Footwork. Eight bars of original drums, with a two-bar solo hi-hat intro.

Set NOTES_HATS to legacy, plates or long_ring. The legacy rendering uses
per-note decay as a proxy for intermediate pedal positions. The other kit
pieces, event times, strengths, drum numbers and random seeds are identical.
"""
import os

from notes import Note, RockKit, Song, Track, place
from notes.ir.gm import GM_DRUMS


def footwork(model):
    strokes = []

    def hit(bar, beat, name, strength, **params):
        sound = Note(GM_DRUMS[name], .0625, strength).param(sound=name, **params)
        strokes.append((4*bar+beat, sound))

    def stick(bar, beat, strength, gap=0.):
        name = 'open_hat' if gap > 0 else 'hat'
        if model == 'legacy':
            # Constant 35 ms to 450 ms, geometrically interpolated.
            decay = (.035/.45)**(1.-gap) if gap else 1.
            hit(bar, beat, name, strength, decay=decay)
        else:
            hit(bar, beat, name, strength, hat_openness=gap)

    def foot(bar, beat, strength=.6):
        hit(bar, beat, 'pedal_hat', strength)

    # Close with the foot, then strike twice without closing the pair.
    for beat, strength, gap in [(0, .79, 0), (.51, .44, 0), (.76, .52, .12),
                                (1, .72, .24), (1.51, .52, .46), (2, .74, .66),
                                (2.51, .64, .86)]:
        stick(0, beat, strength, gap)
    foot(0, 3.)
    stick(0, 3.53, .42)
    stick(1, 0., .84, 1.)
    stick(1, .75, .51, 1.)
    foot(1, 2., .69)
    stick(1, 2.50, .50)
    stick(1, 3., .73)
    stick(1, 3.50, .53, .32)
    stick(1, 3.76, .38, .32)

    # Backbeat with a displaced kick, ghost notes and changing pedal pressure.
    kicks = [(0., .75, 2., 2.5), (0., 1.5, 2.25, 3.73), (0., 1.75, 2.5),
             (0., .75, 2.25, 2.75, 3.53), (0., 1.5, 2., 3.75)]
    for bar, offsets in enumerate(kicks, 2):
        for beat in offsets:
            hit(bar, beat, 'kick', .85 if beat == 0 else .7 if beat % 1 else .79)
        hit(bar, 1.016, 'snare', .77 if bar != 4 else .62)
        hit(bar, 3.014, 'snare', .84 if bar != 4 else .7)
        hit(bar, 1.767 if bar % 2 else 2.768, 'snare', .345)
        if bar in (2, 3):
            for i, velocity in enumerate((.66, .43, .61, .47, .72, .44, .6, .69)):
                gap = (0., .08, 0., .1, 0., .22, .15, .81)[i] if bar == 2 else .06*i
                stick(bar, i*.5+.013*(i % 2), velocity, gap)
            if bar == 3:
                stick(bar, 2.76, .36, .3)
        elif bar == 4:
            stick(bar, 0., .58, 1.)
            foot(bar, 1.)
            stick(bar, 1.5, .47)
            stick(bar, 2., .6, .78)
            foot(bar, 3.)
            stick(bar, 3.53, .48)
        else:
            for i, v in enumerate((.70, .44, .62, .49, .72, .48, .64, .58)):
                stick(bar, i*.5+.01*(i % 2), v, min(1., (i//2)*(.13 if bar == 5 else .3)))
            for beat in (.76, 2.765):
                stick(bar, beat, .34, .12 if bar == 5 else .5)

    # Short tumbling fill and a final open hit stopped by the foot.
    foot(7, 0.)
    for i, name in enumerate(('snare', 'snare', 'tom_hi', 'tom_mid', 'tom_mid', 'tom_lo')):
        hit(7, .125+i*.25, name, (.72, .46, .74, .58, .77, .87)[i])
    hit(7, 2., 'kick', .9)
    stick(7, 2., .88, 1.)
    foot(7, 3.5, .74)
    kit = RockKit(hat_model=model, hat_color=.5 if model == 'plates' else 0.,
                  hat_diffusion=1. if model == 'long_ring' else 0.,
                  resonant_snare=True, wire_brightness=.6, wire_tau=.085, rimshot=.15)
    return Song(Track('kit', kit)(place(strokes, length=32)), bpm=104, seed=271,
                sample_rate=44100, title='Footwork', loudness=-22.)


song = footwork(os.environ.get('NOTES_HATS', 'plates'))
