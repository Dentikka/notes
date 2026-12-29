"""Rim Hour. Exposed snare accents become a half-time drum groove."""
import os
from fractions import Fraction

from notes import RockKit, Song, Track, hit, place


def build(response=1.):
    events = []

    def add(tick, sound, strength, **params):
        events.append((Fraction(tick, 4), hit(sound, .1, strength).param(**params)))

    for bar in range(10):
        start = bar*16
        if bar in (0, 1, 8, 9):
            for tick, strength in ((0, .9), (6, .28), (10, .77)):
                if bar == 9 and tick:
                    break
                add(start+tick, "snare", strength, rimshot=1.)
            if bar in (1, 8):
                add(start+14, "snare", .37, hit_position=.8)
                add(start+15, "snare", .24, snare_mute=.5)
            continue
        if bar == 2:
            add(start, "crash", .52)
        for tick in range(0, 12 if bar == 7 else 16, 2):
            add(start+tick, "hat" if bar < 6 else "ride", .47 if tick%4 == 0 else .29)
        for tick in ((0, 3, 6, 11) if bar%2 else (0, 5, 10)):
            add(start+tick, "kick", .88 if tick == 0 else .69)
        add(start+8, "snare", .79+.03*(bar-2), rimshot=1.)
        add(start+7, "snare", .22, hit_position=.7)
        if bar == 7:
            for j, sound in enumerate(("snare", "tom_hi", "tom_mid", "tom_floor")):
                add(start+12+j, sound, .57+.09*j)
        else:
            add(start+14, "snare", .33, rimshot=.55)
    kit = RockKit.acoustic(snare_model="club", stick_pulse=1., snare_settle=1., rim_response=response,
                           kick_rebound=.5, shell_overheads=.28, shell_ambience=.08)
    return Song(Track("kit", kit)(place(events, length=40)), title="Rim Hour",
                bpm=96, sample_rate=44100, seed=377, loudness=-27.)


song = build(float(os.getenv("NOTES_RIM_RESPONSE", "1")))
