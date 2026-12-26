"""Two optional procedural snare voicings. The same two bars repeat on each."""
from math import log2

from notes import RockKit, Song, Track, steps

# Tune shifts the membrane and default resonances together. Compensate
# custom frequencies so their requested sounding frequencies survive that shift.
ratio = 179 / 195
settings = dict(resonant_snare=True, wire_brightness=.6, wire_tau=.085, tune=12*log2(ratio))
peaks = ((366., .108, .158), (421., .054, .129), (456., .034, .112),
         (525., .026, .117), (695., .012, .12), (806., .009, .12))
lower = RockKit(**settings)
ringing = RockKit(**settings, snare_modes=tuple((hz/ratio, gain, tau) for hz, gain, tau in peaks))

pattern = steps(snare="....X..x..x.X...", step=.25) * 2
song = Song(Track("lower", lower)(pattern) + Track("ringing", ringing)(pattern),
            bpm=100, seed=17, title="Two snare voicings")
