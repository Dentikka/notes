"""Pocket Change. A syncopated quartet in D Dorian with a half-time bridge."""
from fractions import Fraction

from notes import BassGuitar, Chorus, EPiano, Filter, Note, RockKit, Room, SingleCoilGuitar, Song, Track, place
from notes.ir import GM_DRUMS

# Root, shell including the 9th or 13th, two strings for the guitar.
CHORDS = {
    'D': (38, (53, 60, 64), (65, 69)),
    'G': (31, (53, 59, 64), (64, 71)),
    'B': (34, (53, 57, 62), (65, 69)),
    'C': (36, (52, 58, 62), (64, 67)),
    'F': (29, (52, 57, 60), (64, 69)),
    'A': (33, (55, 58, 61), (64, 67)),
}
CHART = 'DG' 'DGDG' 'DGBC' 'BFCA' 'DA' 'DGDG' 'BA' 'D'
END = 4*len(CHART)


def at(bar, tick):
    # Late second and fourth sixteenths. Keep the eighths on the grid.
    return 4*bar + Fraction(tick, 4) + (Fraction(3, 100) if tick % 2 else 0)


def rhythm():
    bass, drums = [], []
    for bar, symbol in enumerate(CHART):
        root = CHORDS[symbol][0]
        last = bar == len(CHART)-1
        bridge = 10 <= bar < 14
        solo = 14 <= bar < 16
        slap = 16 <= bar < 20

        def hit(tick, sound, vel, gate=.09, *, start=bar, lag=0., **kw):
            note = Note(GM_DRUMS[sound], gate, vel).param(sound=sound, **kw)
            drums.append((at(start, tick)+Fraction(str(lag)), note))

        if last:
            bass.append((at(bar, 0), Note(root, 2.66, .8).param(technique='finger')))
            hit(0, 'kick', .9)
            hit(0, 'crash', .62, 2.76, cymbal_choke=True)
            hit(11, 'pedal_hat', .5)
            break
        # The little chromatic pickup always leads to the following root.
        target = CHORDS[CHART[bar+1]][0]
        approach = target-1 if target > 29 else target+1
        if bridge:
            line = [(0, 0, 6, .78), (7, 7, 1, .6), (10, 12, 3, .64), (14, approach-root, 2, .53)]
            kicks = [0, 7, 10]
        elif bar in (9, 15, 21):
            line = [(0, 0, 2, .8), (3, 0, 1, .52), (6, 12, 4, .75)]
            kicks = [0, 3, 6]
        elif bar % 2:
            line = [(0, 0, 4, .8), (5, 7, 1, .54), (6, 10, 2, .73),
                    (9, 12, 2, .72), (12, 7, 1, .52), (14, approach-root, 2, .62)]
            kicks = [0, 6, 9]
        else:
            line = [(0, 0, 3, .81), (3, 0, 1, .54), (6, 12, 2, .69),
                    (8, 7, 2, .73), (11, 0, 1, .61), (14, 3 if symbol == 'D' else 4, 2, .73)]
            kicks = [0, 3, 8, 11]
        for tick, step, gate, v in line:
            technique = 'finger'
            if gate == 1:
                technique = 'mute'
            elif slap or solo:
                technique = 'thumb' if step == 0 else 'pop' if step == 12 else 'finger'
            note = Note(root+step, gate*.25-.072, v).param(technique=technique)
            bass.append((at(bar, tick), note))
        for tick in kicks:
            hit(tick, 'kick', .86 if tick == 0 else .69 if tick % 2 else .75)
        if bar in (2, 10, 16):
            hit(0, 'crash', .53)
        if solo:
            hit(4, 'pedal_hat', .5)
            hit(12, 'pedal_hat', .48)
        else:
            for tick in ((8,) if bridge else (4, 12)):
                if tick == 12 and bar in (9, 21):
                    continue
                hit(tick, 'snare', .82 if slap else .75, lag=.026)
            if bar in (1, 3, 7, 17, 19):
                hit(10, 'snare', .28, lag=.018)
            for tick in range(0, 16, 2):
                if (tick == 0 and bar in (2, 10, 16)) or (tick >= 10 and bar in (9, 21)):
                    continue
                vel = .53 if tick % 4 == 0 else .38
                if bridge:
                    hit(tick, 'ride_bell' if tick == 6 else 'ride', vel, ride_position=.52)
                else:
                    hit(tick, 'hat', vel, hat_openness=.41 if tick == 14 and bar % 2 else .09)
        if bar in (9, 15, 21):
            for j, name in enumerate(('snare', 'tom_hi', 'tom_mid', 'tom_lo')):
                hit(10+j, name, .48+.083*j)
    return place(bass, length=END), place(drums, length=END)


def electric():
    events = []
    # The minor third falls back to the tonic. An answer climbs to the sixth.
    hook = [
        [(2, 69, 3), (6, 72, 2), (9, 69, 2), (11, 65, 3), (14, 62, 2)],
        [(0, 64, 5), (7, 67, 1), (8, 69, 3), (11, 71, 4)],
        [(2, 69, 3), (6, 72, 2), (9, 74, 4), (14, 72, 2)],
        [(0, 71, 3), (3, 69, 2), (6, 67, 6)],
    ]
    lines = {
        2: hook[0], 3: hook[1], 4: hook[2], 5: hook[3],
        8: [(6, 65, 3), (9, 69, 2), (12, 72, 4)],
        9: [(0, 70, 2), (3, 67, 2), (6, 64, 3)],
        13: [(8, 64, 3), (11, 61, 2), (14, 60, 2)],
        16: hook[0], 17: hook[1],
        18: [(2, 69, 3), (6, 72, 2), (9, 74, 3), (12, 77, 4)],
        19: [(0, 76, 5), (6, 74, 2), (9, 71, 3), (14, 69, 2)],
        20: [(0, 70, 5), (6, 69, 2), (9, 65, 4), (14, 62, 2)],
        21: [(0, 64, 2), (3, 67, 2), (6, 61, 3)], 22: [(0, 62, 11)],
    }
    for bar, line in lines.items():
        for tick, pitch, size in line:
            string = 1 if pitch >= 69 else 2 if pitch >= 64 else 3
            velocity = (.77 if size > 2 else .64) * (1.08 if 16 <= bar <= 19 else 1.)
            params = dict(string=string)
            if size > 3:
                params.update(vibrato=.093, vibrato_delay=.16)
            if tick == 2:
                params.update(slide=-2., slide_time=.052)
            if (bar, tick) in ((3, 8), (17, 8), (18, 12), (20, 6)):
                params.update(legato=True)
            tone = Note(pitch, size*.25-.063, velocity).param(**params)
            events.append((at(bar, tick), tone))
    for bar in (6, 7, 10, 11, 12):
        for tick in ((3, 9, 14) if bar < 10 else (6, 14)):
            for j, pitch in enumerate(CHORDS[CHART[bar]][2]):
                note = Note(pitch, .21, .53).param(string=2-j, pick_hardness=.33)
                events.append((at(bar, tick)+Fraction(j, 50), note))
    return place(events, length=END)


def keys():
    events = []
    for bar, ch in enumerate(CHART):
        if bar < 2 or bar in (14, 15):
            continue
        accents = [(0, .55), (7, .23), (12, .39)] if bar % 2 == 0 else [(2, .62), (10, .45)]
        if bar in (6, 7) or 10 <= bar < 14:
            accents = [(0, 1.24), (10, .59)]
        if bar in (9, 21):
            accents = [(0, .26), (3, .27), (6, .76)]
        if bar == 22:
            accents = [(0, 2.72)]
        for tick, dur in accents:
            for j, p in enumerate(CHORDS[ch][1]):
                events.append((at(bar, tick)+Fraction(j, 80), Note(p, dur, .34 if tick else .40)))
    # Short solo across the half-time section.
    phrases = {
        6: [(2, 74, 3), (6, 77, 2), (9, 76, 2), (12, 72, 3)],
        7: [(0, 71, 5), (6, 69, 2), (9, 67, 6)],
        10: [(0, 69, 5), (7, 72, 1), (8, 74, 4), (13, 77, 2)],
        11: [(0, 76, 7), (9, 72, 2), (11, 69, 4)],
        12: [(0, 70, 2), (3, 72, 2), (6, 74, 3), (10, 76, 2), (12, 79, 3)],
        13: [(0, 76, 4), (4, 73, 4)],
    }
    for bar, line in phrases.items():
        for tick, p, size in line:
            events.append((at(bar, tick), Note(p, .25*size-.065, .79 if size > 2 else .67)))
    return place(events, length=END)


def build():
    low, beat = rhythm()
    room = Room(size=.39, decay=.48, damp=.62, mix=.115)
    drums = RockKit(cymbal_model='bronze', hat_model='plates', hat_color=.38,
                    resonant_snare=True, wire_brightness=.51, rimshot=.14)
    kit = Track('kit', drums, gain=-1.)(beat)
    bass = Track('bass', BassGuitar.articulated(tone=.59), gain=-.85)(low)
    piano = Track('tines', EPiano(tine=.19, index=1.27, release=.15), gain=-1., pan=-.25,
                  fx=(Filter(cutoff=4900.), Chorus(mix=.17, depth=.0012), room))(keys())
    lead = SingleCoilGuitar.flatwound(drive=.24, tone=.41, pick_hardness=.51)
    guitar = Track('electric', lead, gain=13., pan=.12, fx=(room,))(electric())
    return Song(kit | bass | piano | guitar, title='Pocket Change', bpm=109, key='D minor',
                sample_rate=44100, seed=584, loudness=-22.)


song = build()
