"""Half-light: an original eight-bar riff for a single guitar.

Use NOTES_RHYTHM_BANK for a direct, numeric SpectralBank. Set
NOTES_RHYTHM_BASELINE=1 to bypass the new guitar options on the same score.
"""
from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path

from notes import ElectricGuitar, Note, Song, SpectralGuide, Track, place
from notes.engine import build_instrument


def phrase():
    items = []

    def strike(at, length, velocity, tones, *, decay=None, up=False):
        # String 6 is low E. Release together even on a raked attack.
        order = list(reversed(tones)) if up else tones
        for i, (string, pitch) in enumerate(order):
            offset = Fraction(i, 60 if up else 48)
            note = Note(pitch, Fraction(length)-offset, velocity*(1-.055*i)).param(string=string)
            if decay is not None:
                note = note.param(palm_mute=True, mute_decay=decay)
            items.append((Fraction(at)+offset, note))

    def pulse(at, v, pitch=45, string=5, decay=1.05, gate=.375):
        strike(at, gate, v, [(string, pitch)], decay=decay)

    a = [(5, 45), (4, 52), (3, 57)]
    c = [(5, 48), (4, 55), (3, 60)]
    d = [(5, 50), (4, 57), (3, 62)]
    g = [(6, 43), (5, 50), (4, 55)]
    f = [(6, 41), (5, 48), (4, 53)]
    em = [(6, 40), (5, 47), (4, 52)]

    # Two calls on a low A pedal with different off-beat answers.
    for start in (0, 8):
        pulse(start, .82, decay=1.45)
        pulse(start+.5, .61, decay=.72, gate=.25)
        pulse(start+.75, .68, decay=.84, gate=.25)
        strike(start+1, .875, .83, c)
        pulse(start+2, .65)
        strike(start+2.5, .625, .78, d, up=True)
        pulse(start+3.25, .66, 48)
        pulse(start+3.75, .76, 43, 6, gate=.25)
        strike(start+4, 1.375, .87, a)
        pulse(start+5.5, .59, decay=.76)
        if not start:
            strike(6, .625, .75, g)
            strike(6.75, .75, .73, [(4, 52), (3, 55)], up=True)
        else:
            strike(14, .75, .77, [(4, 55), (3, 59)])
            strike(14.75, .875, .84, [(4, 57), (3, 60)], up=True)

    # A wider, quieter answer in sixths above the low strings.
    strike(16, 1.75, .66, f)
    strike(18, .875, .61, [(4, 53), (2, 62)])
    strike(19, .875, .64, [(4, 52), (2, 60)], up=True)
    strike(20, 1.25, .7, em)
    pulse(21.5, .61, 40, 6)
    pulse(22, .69, 43, 6)
    pulse(22.5, .76, 45, 5)
    pulse(23, .79, 48, 5)
    # Return to the opening rhythm, hold the final A.
    pulse(24, .86, decay=1.45)
    pulse(24.5, .61, gate=.25)
    pulse(24.75, .7, gate=.25)
    strike(25, .875, .84, c)
    pulse(26, .71)
    strike(26.5, .625, .8, d, up=True)
    strike(27.25, .625, .74, g)
    strike(28, 3.5, .88, a)
    return place(items, length=32)


def play(path=None, *, baseline=False):
    guide = None
    if path and not baseline:
        bank = json.loads(Path(path).read_text())
        guide = SpectralGuide(bank=build_instrument({**bank, 'formant_mix': .8}))
    new = {} if baseline else dict(damp_replucks=True, pickup_guide=guide, guide_muted=False,
                                   mute_loss_tilt=.18, mute_rise=.024, mute_reference_pitch=50.)
    guitar = ElectricGuitar(drive=.65, tone=.5, level=.155, fretting=True,
                            pickup_position=.06, pickup_width=.04, pickup_q=.7, **new)
    return Song(Track('guitar', guitar)(phrase()), bpm=114, seed=271, sample_rate=44100,
                loudness=-22, title='Half-light')


song = play(os.environ.get('NOTES_RHYTHM_BANK'), baseline=os.environ.get('NOTES_RHYTHM_BASELINE') == '1')
