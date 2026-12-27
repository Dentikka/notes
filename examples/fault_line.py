"""Fault Line. Distorted guitar trio in 7/8, grouped 2 + 2 + 3."""
from fractions import Fraction

from notes import EQ, BassGuitar, Delay, Note, PedalDrive, RockKit, Room, SingleCoilGuitar, Song, Track, place, strum
from notes.ir import GM_DRUMS

# C# minor. A tight semitone motif opens into a longer line over the same pedal.
ROOTS = {'c': (5, 4), 'A': (6, 5), 'B': (5, 2), 'E': (6, 0), 'f': (6, 2), 'G': (6, 4)}
CHART = 'cccB' 'cAcB' 'AEfG' 'cABE' 'AfBG' 'cAcB' 'Gc'
TUNING = (64, 59, 55, 50, 45, 40)
TOTAL = 91


def at(bar, eighth):
    return (7*bar+Fraction(str(eighth)))/2


def riff():
    events = []

    def strike(i, k, pitch, size, velocity, string, **motion):
        assert 0 <= pitch-TUNING[string-1] <= 20
        n = Note(pitch, Fraction(str(size))/2, velocity).param(string=string, **motion)
        events.append((at(i, k), n))

    def power(i, k, size, level, up=False):
        string, fret = ROOTS[CHART[i]]
        grip = [None]*6
        grip[6-string:9-string] = [fret, fret+2, fret+2]
        stroke = strum(tuple(grip), size/2, vel=level, spread=.033, direction='up' if up else 'down')
        events.append((at(i, k), stroke))

    for i in [0, 1, 2, 3, 4, 5, 6, 7, 20, 21, 22, 23]:
        s, f = ROOTS[CHART[i]]
        root = TUNING[s-1]+f
        power(i, 0, 1.53, .88 if i >= 4 else .8)
        if i in (3, 7, 23):
            power(i, 2, 1.32, .75, True)
            strike(i, 4, 59, .93, .73, 3)
            strike(i, 5, 63, 1.57, .81, 3, slide=-2., slide_time=.065)
            continue
        for k in (2, 3):
            strike(i, k, root, .72, .68 if k == 2 else .57, s,
                   palm_mute=True, mute_rise=.009, mute_decay=1.09)
        if i in (5, 21):
            strike(i, 4, 64, 1.44, .75, 2)
            strike(i, 5.5, 61, 1.28, .71, 2)
        elif i in (1, 6, 22):
            strike(i, 4, 64, .89, .78, 2)
            strike(i, 5, 63, .82, .71, 2, legato=True)
            strike(i, 6, 61, .8, .67, 2, legato=True)
        else:
            strike(i, 4, 63, .92, .74, 3)
            strike(i, 5, 64, 1.78, .82, 3, legato=True, vibrato=.083, vibrato_delay=.15)
    # First a half-time breath on bass and toms, then a bent single-note response.
    lines = {
        8: [(0, 64, 4.7), (5, 61, 1.8)], 9: [(0, 59, 5.5)],
        10: [(0, 61, 1.8), (2, 64, 1.83), (4, 66, 2.73)],
        11: [(0, 68, 3.75), (4, 63, 1.76), (6, 67, .91)],
        12: [(0, 68, 1.84), (2, 71, 1.7), (4, 75, 1.), (5, 76, 1.87)],
        13: [(0, 73, 3.9), (4, 71, 1.86), (6, 69, .89)],
        14: [(0, 66, 1.82), (2, 68, 1.77), (4, 69, 2.9)],
        15: [(0, 71, 4.72), (5, 68, 1.73)],
        16: [(0, 73, 1.8), (2, 76, 1.84), (4, 78, 2.94)],
        17: [(0, 81, 1.78), (2, 80, 1.84), (4, 76, 1.91), (6, 73, .86)],
        18: [(0, 75, 1.85), (2, 71, 1.87), (4, 66, 1.9), (6, 63, .87)],
        19: [(0, 68, 3.83), (4, 67, .87), (5, 68, 1.32)],
    }
    for i, line in lines.items():
        for k, p, gate in line:
            motion = {}
            if (i, k) in ((14, 4), (16, 4)):
                motion.update(bend=2., bend_time=.32)
            if (i, k) in ((10, 4), (12, 0), (16, 0), (19, 0)):
                motion.update(slide=-2., slide_time=.084)
            if gate > 2.4:
                motion.update(vibrato=.115, vibrato_delay=.39 if 'bend' in motion else .24)
            if (i, k) in ((12, 5), (17, 2), (19, 5)):
                motion.update(legato=True)
            v = .66 if i < 10 else .84 if k == 0 else .78
            strike(i, k, p, gate, v, 1 if p >= 73 else 2 if p >= 64 else 3, **motion)
    for k in (0, 2, 4):
        power(24, k, 1.08, .73+.024*k)
    power(25, 0, 6.38, .82)
    return place(events, length=TOTAL)


def rhythm():
    hits, notes = [], []
    for i, symbol in enumerate(CHART):
        string, fret = ROOTS[symbol]
        root = TUNING[string-1]+fret-12

        def hit(k, name, v, *, bar=i, **kw):
            hits.append((at(bar, k), Note(GM_DRUMS[name], .105, v).param(sound=name, **kw)))

        if i < 2:
            if i == 1:
                for k, sound in enumerate(('tom_hi', 'tom_mid', 'tom_lo'), 4):
                    hit(k, sound, .57+.1*(k-4))
            continue
        if i in (2, 4, 12, 16, 20, 25):
            hit(0, 'crash', .62)
        if i == 25:
            hit(0, 'kick', .9)
            notes.append((at(i, 0), Note(root, 3.1, .84).param(technique='pick')))
            break
        if i == 24:
            pattern = [(0, 0, 1.), (2, 0, 1.), (4, 0, 1.)]
            kicks = (0, 2, 4)
        elif 8 <= i < 12:
            pattern = [(0, 0, 3.8), (4, 7, 1.85), (6, 12, .85)]
            kicks = (0, 3)
        elif 12 <= i < 20:
            pattern = [(0, 0, 1.84), (2, 7, 1.57), (4, 0, 2.54)]
            kicks = (0, 3, 4)
        else:
            pattern = [(0, 0, 1.53), (2, 0, .77), (3, 0, .79), (4, 7, 1.81), (6, 0, .73)]
            kicks = (0, 3, 4) if i % 2 == 0 else (0, 4, 6)
        for k, step, gate in pattern:
            v = .82 if k == 0 else .73 if k == 4 else .62
            style = 'finger' if 8 <= i < 12 else 'mute' if k == 3 else 'pick'
            notes.append((at(i, k), Note(root+step, gate/2, v).param(technique=style)))
        for k in kicks:
            hit(k, 'kick', .87 if k == 0 else .76)
        if i == 24:
            for k in kicks:
                hit(k, 'snare', .81)
            continue
        fill = i in (7, 11, 19, 23)
        if 8 <= i < 12:
            hit(2, 'tom_lo', .53)
            hit(4, 'snare', .71)
            hit(0, 'ride', .43)
            hit(4, 'ride', .49)
        else:
            hit(2.03, 'snare', .79)
            if not fill:
                hit(5.04, 'snare', .74)
            for k in range(7):
                if (k == 0 and i in (2, 4, 12, 16, 20)) or (fill and k >= 5):
                    continue
                vel = .53 if k in (0, 2, 4) else .34
                if 12 <= i < 20:
                    hit(k, 'ride', vel, ride_position=.55)
                else:
                    hit(k, 'hat', vel, hat_openness=.33 if k == 6 else .14)
        if fill:
            hit(5, 'tom_hi', .62)
            hit(5.5, 'tom_mid', .68)
            hit(6, 'tom_lo', .79)
    return place(notes, length=TOTAL), place(hits, length=TOTAL)


def build():
    low, beat = rhythm()
    stage = PedalDrive.rodent(.71, .72)
    amp = SingleCoilGuitar.flatwound(drive_stage=stage, tone=.39, pick_hardness=.54)
    fx = (EQ(low=-1.9, low_freq=170., mid=1., mid_freq=970., mid_q=.85, high=-1.5, high_freq=3100.),
          Delay(time=.75, feedback=.16, mix=.076, tone=2400), Room(size=.5, decay=.62, damp=.57, mix=.12))
    electric = Track('electric', amp, fx=fx)(riff())
    bass = Track('bass', BassGuitar.articulated(tone=.59), gain=-3.)(low)
    kit = RockKit(cymbal_model='bronze', hat_model='plates', hat_color=.42,
                  resonant_snare=True, wire_brightness=.51, rimshot=.17)
    drums = Track('kit', kit, gain=-1.5)(beat)
    return Song(electric | bass | drums, title='Fault Line', meter='7/8', key='C# minor',
                bpm=108, tempo=[(0, 106), (7, 109), (28, 102), (42, 110), (56, 114),
                                (70, 111), (84, 104), (87.5, 85)], seed=429, sample_rate=44100, loudness=-22.)


song = build()
