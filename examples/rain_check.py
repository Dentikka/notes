"""Rain Check. Snare call, syncopated kit answer, a roll and a dry stop."""
import os
from fractions import Fraction as Q

from notes import RockKit, Song, Track, hit, place, snare_flam, snare_roll


def build(settle, pulse=0., *, model="club", low_mode=0.):
    events = []
    for bar in range(12):
        def add(step, sound, power, start=4*bar, **params):
            events.append((start+Q(step, 4), hit(sound, .1, power).param(**params)))

        if bar in (0, 1, 8, 11):
            for t, v, mute in [(0, .82, 0.), (3, .32, .5), (4, .71, 1.), (7, .36, 0.),
                               (9, .65, .5), (10, .41, 0.), (12, .91, 1.)]:
                if bar == 11 and t >= 7:
                    break
                add(t, "snare", v, snare_mute=mute, hit_position=.45 if bar == 1 else .04)
            if bar == 1:
                events.append((8-Q(5, 16), snare_flam(gap=Q(1, 16), vel=.69)))
            if bar == 11:
                add(4, "kick", .92)
            continue
        if bar == 9:
            events.append((36, snare_roll(3.5, hits=29, vel=.24, end_vel=.83, seed=201)))
            add(14, "tom_floor", .8)
            continue
        if bar in (2, 6, 10):
            add(0, "crash", .51)
        for t in (0, 6, 9, 14) if bar % 2 == 0 else (0, 3, 10):
            add(t, "kick", .84 if t == 0 else .7)
        for t in range(0, 12 if bar in (5, 7) else 16, 2):
            add(t, "ride" if bar >= 6 else "hat", .46 if t % 4 == 0 else .31)
        add(4, "snare", .82, snare_mute=.12)
        add(7, "snare", .26, hit_position=.7)
        if bar in (5, 7):
            for n, drum in enumerate(("snare", "tom_hi", "tom_mid", "tom_floor")):
                add(12+n, drum, .54+n*.09)
        else:
            add(12, "snare", .89, snare_mute=.9 if bar % 2 else 0.)
            add(15, "snare", .29, snare_mute=.5)
    kit = RockKit.acoustic(snare_model=model, snare_low_mode=low_mode, snare_settle=settle,
                           kick_rebound=.5, floor_contact=1.,
                           shell_overheads=.39, shell_ambience=.12, stick_pulse=pulse)
    return Song(Track("kit", kit)(place(events, length=48)), title="Rain Check", bpm=102,
                seed=320, sample_rate=44100, loudness=-23.)


song = build(float(os.getenv("NOTES_SNARE_SETTLE", "1")), float(os.getenv("NOTES_STICK_PULSE", "0")),
             model=os.getenv("NOTES_SNARE_MODEL", "club"), low_mode=float(os.getenv("NOTES_SNARE_LOW", "0")))
