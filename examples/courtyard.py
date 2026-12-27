"""Courtyard, a syncopated acoustic guitar and bass duet in D.

Set NOTES_COURTYARD to prepared or legacy for a level-matched comparison.
The four-bar pickup section is played by the guitar alone.
"""
import os

from notes import BassGuitar, Note, Room, Song, SteelGuitar, Track, place, strum

# Root on one of the bottom three strings, inner shell on D and G.
# The bass takes over the bottom notes when it enters.
OPEN = (64, 59, 55, 50, 45, 40)
D = ((4, 0), (4, 2), 38, 33)
B = ((5, 2), (4, 2), 35, 42)
E = ((6, 0), (0, 0), 28, 35)
A = ((5, 0), (2, 0), 33, 40)
G = ((6, 3), (4, 4), 31, 38)
GM = ((6, 3), (2, 3), 31, 38)
FS = ((6, 2), (2, 2), 30, 37)
B7 = ((5, 2), (1, 2), 35, 42)
CHANGES = (D, B, E, A, D, B, E, A, G, GM, FS, B7, E, A, D, A, D, B, E, A, D)

# (beat, string, fret, gate, attack). A negative attack is a slur.
CALL = [(.5, 1, 2, .70, .77), (1.25, 1, 5, .25, .79), (1.52, 1, 2, .68, -.75),
        (2.5, 1, 0, .39, .65), (3.02, 2, 2, .65, .71)]
ANSWER = [(.02, 2, 3, 1.12, .73), (1.52, 1, 2, .62, .70), (2.5, 2, 3, .46, .71),
          (3.26, 2, 0, .62, .61)]
LIFT = [(.25, 2, 0, .69, .66), (1.01, 2, 3, .40, .72), (1.5, 1, 0, 1.22, .76),
        (3.04, 1, 2, .37, .70), (3.5, 1, 3, .38, -.74)]
TURN = [(.02, 1, 5, 1.16, .79), (1.5, 1, 3, .36, .72), (2.03, 1, 0, .67, .69),
        (3.49, 2, 2, .38, .62)]
LINES = [
    CALL, ANSWER, LIFT, [(0, 1, 5, .83, .78), (1.53, 1, 0, .36, .64), (2.05, 2, 2, .89, .66)],
    CALL, ANSWER, LIFT, TURN,
    [(.48, 1, 7, .7, .81), (1.26, 1, 5, .4, -.79), (2.01, 1, 3, 1.22, .77)],
    [(.02, 1, 3, .70, .74), (.76, 1, 5, .24, .69), (1.03, 1, 6, 1.14, -.8),
     (2.52, 1, 5, .47, .77), (3.23, 1, 3, .49, .69)],
    [(.03, 1, 2, .88, .75), (1.51, 2, 2, .61, .65), (2.26, 1, 0, .68, .69),
     (3.02, 1, 2, .43, -.74)],
    [(.10, 2, 4, .91, .77), (1.47, 1, 2, .37, .75), (2.02, 1, 5, .36, .8),
     (2.51, 1, 2, .78, -.77)],
    [(.01, 1, 3, 1.29, .78), (1.53, 1, 2, .66, .69), (2.26, 1, 0, .43, .71),
     (3., 2, 3, .65, .66)],
    [(0., 2, 2, .93, .69), (1.54, 2, 3, .42, .65), (2., 1, 0, .83, .72)],
    [(.03, 1, 2, 1.56, .71)], [(2.46, 1, 0, .43, .58), (3.49, 2, 2, .44, .68)],
    CALL, ANSWER, LIFT, TURN,
]


def guitar_part():
    notes = []
    for bar, line in enumerate(LINES):
        root, shell, _, _ = CHANGES[bar]
        first = 4*bar
        if bar < 4:
            string, fret = root
            bass = Note(OPEN[string-1]+fret, .89, .56).param(string=string, pick_hardness=.32)
            notes.append((first+.04, bass))
        # Two-note stabs leave the top line clear. Reverse the light upbeats.
        beats = ((1., .37, .44), (2.2, .44, .52), (3.52, .33, .45)) if bar < 4 else (
            ((0., .45, .54), (1.49, .27, .45), (2.48, .63, .53)) if bar % 2 == 0 else
            ((.5, .37, .49), (1.99, .32, .54), (3.49, .29, .46)))
        if bar in (3, 7, 11, 15, 19):
            beats = beats[:-1]
        if bar == 14:
            beats = ((0., 1.07, .45),)
        if bar == 15:
            beats = ((2., .37, .47),)
        for t, gate, weight in beats:
            stroke = strum((None, None, *shell, None, None), gate, vel=weight, spread=.026,
                           direction='up' if weight < .5 else 'down')
            notes.append((first+t, stroke.param(pick_hardness=.36, source_gain_db=-2.7)))
        for t, string, fret, gate, attack in line:
            lift = 4.7 if bar < 4 else 3.6
            scale = .94 if bar < 4 else 1.06 if 8 <= bar < 12 else 1.
            note = Note(OPEN[string-1]+fret, gate, abs(attack)*scale)
            params = dict(string=string, legato=attack < 0, source_gain_db=lift+2.2*(attack < 0))
            if gate > 1. and attack > 0:
                params.update(vibrato=.055, vibrato_delay=.21)
            notes.append((first+t, note.param(**params)))
    notes.append((80, strum((None, None, 0, 2, 0, 2), 4, vel=.59, spread=.16)))
    return place(notes, length=84)


def bass_part():
    notes = []
    for bar in range(4, 20):
        _, _, root, fifth = CHANGES[bar]
        following = CHANGES[bar+1][2]
        approach = following+1 if following == 28 else following-1
        pattern = [(0., root, 1.19, .77), (1.51, fifth, .34, .54),
                   (2.03, root, .94, .68), (3.51, approach, .4, .55)]
        if bar % 2:
            pattern = [(0., root, 1.64, .70), (2., fifth, .91, .62), (3.48, approach, .38, .54)]
        if bar == 14:
            pattern = [(0., 38, 1.2, .75), (1.51, 33, .34, .57), (2., 35, .43, .64),
                       (2.48, 37, .40, .61), (3., 38, .88, .71)]
        if bar == 15:
            pattern = [(0., 40, .72, .67), (.76, 37, .38, .60), (1.27, 35, .47, .63),
                       (2., 33, .88, .78)]
        if bar == 19:
            pattern = [(0., 33, 1.43, .68), (2., 40, .56, .56)]
        for t, pitch, gate, vel in pattern:
            notes.append((4*bar+t, Note(pitch, gate, vel).param(technique='mute' if gate < .36 else 'finger')))
    notes.append((80, Note(38, 3.25, .66)))
    return place(notes, length=84)


def build(mode='prepared'):
    g = SteelGuitar(attack=mode, pick_hardness=.48)
    lead = Track('steel', g, fx=(Room(size=.33, decay=.41, damp=.62, mix=.115),))
    bass = Track('bass', BassGuitar.articulated(tone=.61, clank=.12), gain=-7.)
    return Song(lead(guitar_part()) | bass(bass_part()), bpm=108, key='D major', sample_rate=44100,
                tempo=[(0, 104), (16, 110), (32, 113), (48, 108), (56, 103),
                       (64, 111), (76, 102), (79, 87), (80, 78)],
                seed=347, title='Courtyard', loudness=-23.)


song = build(os.environ.get('NOTES_COURTYARD', 'prepared'))
