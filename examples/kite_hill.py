"""Kite Hill. A fiddle tune in 6/8 for violin, cello and steel strings."""
from fractions import Fraction

from notes import Cello, Note, Rest, Room, Song, SteelGuitar, Track, Violin, cat, place, strum

# Each voice follows the same two dotted beats. Lengths are in eighths.
THEME = [
    [(69, 2), (66, 1), (64, 1), (66, 1), (69, 1)],
    [(73, 2), (71, 1), (69, 2), (64, 1)],
    [(66, 1), (69, 1), (71, 1), (74, 2), (73, 1)],
    [(71, 3), (67, 2), (64, 1)],
    [(69, 2), (66, 1), (64, 1), (66, 1), (62, 1)],
    [(64, 2), (66, 1), (67, 2), (71, 1)],
    [(69, 1), (73, 1), (76, 1), (73, 2), (69, 1)],
    [(74, 4), (69, 1), (66, 1)],
]
MIDDLE = [
    [(66, 5), (64, 1)], [(62, 3), (59, 3)], [], [],
    [(71, 2), (73, 1), (74, 2), (76, 1)], [(79, 3), (78, 2), (76, 1)],
    [(74, 1), (71, 1), (67, 1), (71, 2), (74, 1)], [(73, 4), (71, 1), (68, 1)],
]
RETURN = [
    THEME[0], THEME[1],
    [(66, 1), (69, 1), (71, 1), (74, 1), (76, 1), (78, 1)],
    [(79, 2), (78, 1), (74, 2), (71, 1)],
    [(81, 2), (78, 1), (76, 1), (78, 1), (74, 1)],
    [(76, 2), (74, 1), (71, 2), (67, 1)],
    [(69, 1), (71, 1), (73, 1), (76, 2), (73, 1)],
    [(74, 3), (69, 2), (66, 1)],
]
FIDDLE = [[], [(0, 4), (62, 1), (64, 1)], *THEME, *MIDDLE, *RETURN,
          [(64, 1), (66, 1), (69, 1), (73, 2), (69, 1)], [(74, 6)]]
CELLO_SOLO = [
    [(47, 2), (50, 1), (54, 2), (57, 1)], [(55, 2), (54, 1), (50, 2), (47, 1)],
    [(57, 2), (54, 1), (52, 1), (54, 1), (57, 1)], [(61, 2), (59, 1), (57, 2), (52, 1)],
]
CHANGES = 'DA' 'DABGDEAD' 'BGDABEGA' 'DABGDEAD' 'AD'
# Low to high frets, and the cello's bass and alternate note.
X = None
GRIPS = {
    'D': ((X, X, 0, 2, 3, 2), 38, 45),
    'A': ((X, 0, 2, 2, 2, 0), 45, 40),
    'B': ((X, 2, 4, 4, 3, 2), 47, 42),
    'G': ((3, 2, 0, 0, 0, 3), 43, 50),
    'E': ((0, 2, 2, 0, 0, 0), 40, 47),
}


def low_voice():
    bars = []
    for i, chord in enumerate(CHANGES):
        _, root, alt = GRIPS[chord]
        if i < 4:
            bars.append([])
        elif 10 <= i < 14:
            bars.append(CELLO_SOLO[i-10])
        elif i == 17:
            bars.append([(45, 3), (0, 3)])
        elif i == 27:
            bars.append([(38, 6)])
        elif 14 <= i < 17 or i in (5, 9):
            bars.append([(root, 6)])
        elif 18 <= i < 26 and i % 2:
            bars.append([(root, 2), (0, 1), (alt, 2), (0, 1)])
        else:
            bars.append([(root, 3), (alt, 3)])
    return bars


def bows(chart, fiddle):
    bars = []
    for i, bar in enumerate(chart):
        if not bar:
            bars.append(Rest(3))
            continue
        lead = fiddle != (10 <= i < 14)
        level = (.73 if lead else .47) * (1.09 if 18 <= i < 24 else .85 if i >= 25 else 1.)
        key = f'bow-{i}'
        bits = []
        beat = 0
        for pitch, size in bar:
            gate = Fraction(size, 2)
            v = level * (1. if beat == 0 else .945 if beat == 3 else .81 if beat in (1, 4) else .87)
            if pitch:
                n = Note(pitch, gate, v)
                if beat == 3 and bar[0][0]:
                    n = n.rebow(key, brake=.052, recovery=.062, residual_db=-12.)
            else:
                n = Rest(gate)
            bits.append(n)
            beat += size
        assert beat == 6
        phrase = cat(bits).slur(key, transition=.012, dip_db=3.1, dip_time=.062)
        swell = 1.4 if lead else .45
        bars.append(phrase.bow_dynamics([(0., -1.), (.34, swell), (.67, .3), (1., -11. if i == 27 else -2.2)]))
    return cat(bars)


def guitar():
    events = []
    for i, chord in enumerate(CHANGES):
        grip = GRIPS[chord][0]
        open_pitch = (40, 45, 50, 55, 59, 64)
        bass = next(j for j, fret in enumerate(grip) if fret is not None)
        level = .66 if i < 2 else .51 if i < 10 else .44 if i < 18 else .64
        if i == 27:
            events.append((81, strum(grip, 2.85, vel=.57, spread=.13)))
            break
        if i in (0, 1, 10, 11, 12, 13):
            order = (bass, 3, 4, 5, 4, 3)
            for j, k in enumerate(order):
                velocity = level * (1.12 if j in (0, 3) else .86)
                note = Note(open_pitch[k]+grip[k], .83 if j < 5 else .41, velocity).param(string=6-k)
                events.append((3*i+.5*j, note))
            continue
        root = Note(open_pitch[bass]+grip[bass], 1.13, level*1.12).param(string=6-bass)
        events.append((3*i, root))
        if i == 17:
            continue
        beats = [(1., .34, .71), (1.5, .82, 1.), (2.5, .32, .68)]
        if i < 18:
            beats = beats[1:] if i % 2 else beats[:2]
        if i in (9, 25, 26):
            beats = beats[:1] if i != 26 else beats[:2]
        for offset, gate, weight in beats:
            up = offset != 1.5
            stroke = strum((None, None, None, *grip[3:]), gate, vel=level*weight,
                           spread=.035 if up else .052, direction='up' if up else 'down')
            events.append((3*i+offset, stroke))
    return place(events, length=84)


def build():
    room = Room(size=.39, decay=.63, damp=.57, mix=.145)
    fiddle = Violin(vibrato=.076, pressure=.45, bow_noise=.016, bow_noise_lowpass=4800.,
                    vibrato_profile=((0., .38, 1.), (.53, .86, 1.03), (1., .65, .94)))
    low = Cello.stopped(vibrato=.052, pressure=.55, bow_noise=.021, bow_noise_lowpass=4200.)
    strings = SteelGuitar(attack='prepared', pick_hardness=.40)
    v = Track('fiddle', fiddle, pan=-.12, gain=-2., fx=(room,))(bows(FIDDLE, True))
    c = Track('cello', low, pan=.14, gain=-3., fx=(room,))(bows(low_voice(), False))
    g = Track('steel', strings, pan=.24, gain=4., fx=(room,))(guitar())
    return Song(v | c | g, title='Kite Hill', meter='6/8', bpm=117, key='D major', sample_rate=44100,
                tempo=[(0, 109), (6, 119), (18, 123), (27, 116), (30, 112), (42, 119), (51, 104),
                       (54, 124), (66, 128), (75, 120), (78, 106), (80, 89), (81, 72)],
                seed=183, loudness=-22.)


song = build()
