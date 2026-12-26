"""Original fingerstyle miniature. Optional numeric bank via NOTES_STEEL_BANK."""
import json
import os
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from notes import AcousticGuitar, Note, Song, SpectralBank, SpectralGuide, Track, place
from notes.engine import build_instrument

# String order 6 to 1. Negative frets denote strings that are not played.
OPEN = (40, 45, 50, 55, 59, 64)
SHAPES = (
    (0, 2, 2, 0, 0, 2),     # Em(add9)
    (-1, 3, 2, 0, 0, 0),    # Cmaj7
    (-1, 2, 0, 0, 3, 3),    # G/B
    (2, -1, 0, 2, 3, 2),    # D/F#
    (-1, 0, 2, 0, 1, 0),    # Am7
    (3, 2, 0, 0, 0, 3),     # G
    (-1, 2, 1, 2, 0, 2),    # B7
    (0, 2, 2, 0, 0, 0),     # Em
)


def phrase():
    plucks = []

    def play(bar, beat, string, velocity, fret=None):
        i = 6-string
        fret = SHAPES[bar][i] if fret is None else fret
        assert fret >= 0
        plucks.append((3*bar+Fraction(str(beat)), string, OPEN[i]+fret, velocity))

    # The upper voice enters just behind the thumb, then anticipates the
    # second dotted quarter. Repeated strings stop before the next attack.
    for bar, (bass, accent) in enumerate([(6, .77), (5, .69), (5, .78), (6, .72),
                                           (5, .82), (6, .88), (5, .76)]):
        play(bar, 0, bass, accent)
        play(bar, .022, 1, accent+.04)
        play(bar, .49, 4, accent*.68)
        play(bar, 1.01, 3, accent*.64)
        play(bar, 1.5, 2, accent*.94)
        play(bar, 1.53, 4, accent*.76)
        play(bar, 2., 3, accent*.67)
    play(0, 2.48, 1, .63, 0)
    play(1, 2.51, 2, .62, 3)
    play(2, 2.26, 1, .71, 2)
    play(2, 2.55, 1, .56, 0)
    play(3, 2.5, 2, .57, 0)
    play(4, 2.48, 1, .73, 2)
    play(5, 2.51, 2, .73, 3)
    play(6, 2.19, 2, .66, 1)
    play(6, 2.55, 2, .56, 0)
    for index, string in enumerate((6, 5, 4, 3, 2, 1)):
        play(7, index*.022, string, (.72, .46, .54, .58, .63, .77)[index])

    events = []
    next_onset = {}
    for at, string, pitch, vel in reversed(sorted(plucks)):
        change = 3*(int(at//3)+1)
        end = min(change, next_onset.get(string, change))
        events.append((at, Note(pitch, end-at-Fraction(1, 24), vel).param(string=string)))
        next_onset[string] = at
    return place(reversed(events), length=24)


def build(mode='waveguide', profile=None):
    if mode not in ('waveguide', 'modal', 'bank', 'guided_waveguide', 'guided_modal',
                    'dynamic_waveguide', 'dynamic_modal'):
        raise ValueError('unknown acoustic voice')
    options = dict(model='modal', pick_position=.08, brightness=1., treble_decay=1.5,
                   prompt_decay=.7, pick_noise=.3) if mode.endswith('modal') else {}
    instrument = AcousticGuitar(fretting=True, body_sampling='fixed', **options)
    effects = ()
    if mode == 'bank' or mode.startswith(('guided_', 'dynamic_')):
        if not isinstance(profile, SpectralBank):
            raise ValueError('supply the numeric steel bank via NOTES_STEEL_BANK')
        bank = replace(profile, formant_mix=.8)
        if mode == 'bank':
            instrument = bank
        else:
            effects = (SpectralGuide(bank=bank, level_amount=.5 if mode.startswith('dynamic_') else 0.),)
    guitar = Track('steel', instrument, fx=effects)
    return Song(guitar(phrase()), bpm=84, meter='6/8', key='E minor', seed=271,
                tempo=[(0, 84), (12, 88), (18, 83), (20, 75), (21, 68)],
                title='Evening ferry', loudness=-23)


path = os.environ.get('NOTES_STEEL_BANK')
song = build(os.environ.get('NOTES_STEEL_VOICE', 'waveguide'),
             build_instrument(json.loads(Path(path).read_text())) if path else None)
