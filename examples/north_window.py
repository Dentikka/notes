"""North Window, a piano miniature in 5/4.

NOTES_STRINGS=plain keeps the same pedal and gates without the resonator
bank. "open" adds the string bank and "body" adds the diffuse response as
well. "return" isolates the latter mix's entire resonance contribution
with its own loudness normalization. "keys" is a separate, amplified
demonstration of silently held notes, with the sustain pedal up throughout.
"""
from __future__ import annotations

import os
from fractions import Fraction

from notes import Note, Piano, Song, Track, place


def silent_keys():
    events = []
    for bar, keys in enumerate(((), (57,), (64, 69, 73), (69,))):
        for key in keys:
            events.append((4*bar, Note(key, 3.32, 0.)))
        events.append((4*bar+.25, Note(45, .26, .79)))
    piano = Piano(model='hammer_damped', ring_method='blocks', damper_model='felt', sympathetic=1.5)
    return Song(Track('piano', piano)(place(events, length=16)), title='Strings held in silence', bpm=60,
                sample_rate=44100, seed=103, loudness=-23.)


def north_window(mode):
    # C minor. The opening call groups five beats as 3+2. Its answer
    # anticipates the fourth beat. It returns down an octave after the peak.
    bars = [
        ((36, 43, 51), [(0, 67, 1.24), (1.5, 70, .4), (2., 74, .63), (3., 72, 1.58)], .58),
        ((32, 39, 48), [(.51, 67, .42), (1., 63, 1.27), (2.76, 65, .49), (3.53, 67, 1.18)], .50),
        ((39, 46, 55), [(0., 70, 1.24), (1.47, 74, .39), (2., 77, .63), (3., 75, 1.52)], .57),
        ((34, 41, 50), [(0., 74, .53), (.74, 72, .67), (1.53, 70, 1.01), (3.04, 65, .92)], .46),
        ((29, 41, 48), [(.44, 68, 1.01), (1.55, 72, .39), (2.02, 75, 1.29),
                        (3.56, 77, .34), (4., 75, .76)], .61),
        ((31, 43, 47), [(0., 74, 1.3), (1.54, 71, .76), (2.76, 67, .41),
                        (3.49, 71, .41), (4.02, 74, .72)], .56),
        ((36, 43, 51), [(0., 79, 1.2), (1.5, 82, .37), (1.99, 86, .73), (3.05, 84, 1.45)], .68),
        ((32, 39, 48), [(.26, 82, .36), (.76, 79, .58), (1.51, 75, .85),
                        (2.77, 72, .43), (3.54, 67, .95)], .57),
        ((41, 48, 56), [(0., 65, .81), (1., 68, .47), (1.75, 72, .70),
                        (2.65, 77, .83), (3.75, 80, 1.03)], .63),
        ((31, 38, 47), [(0., 79, .54), (.73, 77, .57), (1.46, 74, .57),
                        (2.35, 71, .82), (3.52, 67, .94)], .53),
        ((36, 43, 51), [(0., 55, 1.25), (1.48, 58, .36), (2., 62, .68), (3., 60, 1.39)], .46),
        ((36, 43, 51), [(.48, 67, 1.), (1.7, 74, .61), (2.54, 72, 2.26)], .39),
    ]
    events, pedal = [], []
    for i, (chord, melody, level) in enumerate(bars):
        start = i*5
        for j, (beat, pitch, gate) in enumerate(melody):
            weight = 1. if beat == 0. or j == len(melody)-1 else .83 if gate < .6 else .91
            events.append((start+Fraction(str(beat))+Fraction(21, 1000), Note(pitch, gate, level*weight)))
        # Gaps in the bass invite the pedal and other strings to answer.
        for j, rhythm in enumerate(((0., .98, 2.27), (0., .75, 1.94))[i%2]):
            gain = (-16., -14., -11.)[j]
            n = Note(chord[j], (.72, .52, .43)[j], level*(.93, .69, .74)[j]).param(source_gain_db=gain)
            events.append((start+rhythm, n))
        if i not in (3, 5, 9, 10, 11):
            n = Note(chord[1]+12, .48, .64*level).param(source_gain_db=-8.)
            events.append((start+3.46, n))
        if i == 11:
            events.append((start+2.51, Note(48, 2.12, .4).param(source_gain_db=-12.)))
            events.append((start+2.56, Note(63, 2.02, .38).param(source_gain_db=-4.)))
        if i in (3, 10):
            # Two dry responses leave room around the next entrance.
            continue
        pedal.append((start+.084, 1.))
        if i in (2, 4, 6, 8):
            pedal.extend([(start+2.52, .22), (start+3.17, 1.)])
        pedal.append((start+(4.36 if i in (5, 9) else 4.68), 0.))
    source = Piano(model='hammer_damped', ring_method='blocks', damper_model='felt',
                   undamped_from=89, sympathetic={'plain': 0., 'open': .25}.get(mode, .5),
                   resonance_diffusion=float(mode in ('body', 'return')), resonance_only=mode == 'return')
    # Lift the isolated response above the absolute loudness gate. Direct
    # and mixed tracks retain unity input gain. All use the same note keys.
    part = Track('piano', source, gain=42. if mode == 'return' else 0.,
                 sustain_pedal=pedal)(place(events, length=60))
    tempo = [(0, 88), (10, 90), (15, 85), (20, 92), (30, 96), (40, 92),
             (45, 84), (50, 80), (55, 74), (57, 63)]
    return Song(part, meter='5/4', tempo=tempo, key='C minor', title='North Window',
                sample_rate=44100, seed=103, loudness=-23.)


def build(mode='open'):
    if mode == 'keys':
        return silent_keys()
    if mode not in ('plain', 'open', 'body', 'return'):
        raise ValueError('expected plain, open, body, return or keys')
    return north_window(mode)


song = build(os.environ.get('NOTES_STRINGS', 'open'))
