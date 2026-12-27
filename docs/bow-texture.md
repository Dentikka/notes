# Bow texture and reversal controls

```python
from notes import Cello, Note, Song, Track, Violin

cello = Cello.chamber(vibrato=.085)
violin = Violin.concert(bow_texture=1., vibrato=.11)
a = (Note(48, 1, .6) + Note(55, 1, .64)).rebow("low", brake=.07, recovery=.1)
b = (Note(63, 1, .52) + Note(67, 1, .61)).slur("high", transition=.022)
song = Song(Track("low", cello)(a) | Track("high", violin)(b), bpm=72)
```

## Synthesis

`bow_texture` accepts 0 to 1 on a bowed instrument or note. Zero is
the default for previous presets. The control drives correlated changes
of pressure, pitch and partial balance. Slow motion spans much of the
bow, neighbouring harmonics share faster colour changes and each mode
has a local component. The controls use a seeded 5 ms grid. The
oscillators share an audio-rate integrated phase. The texture follows a
continuous bow through note changes and reversals. It does not replace
written vibrato or expression.

On a concert violin, `bow_grain` scales both the original drift and
the extra texture. Keep it at zero to suppress both. A nonzero
`bow_noise` still gives friction. The amount of texture is common to
all notes in a single slur, like the other bow controls.

`Cello.chamber()` uses the stopped-note response with `bow_texture=1`
and `cello_model="chamber"`. The body uses all-pass sections and a
pressure-dependent noise spectrum. The harmonic phases disperse while
their steady gains remain unchanged by the all-pass filter. The noise
comes from a synthetic source and follows local harmonic power.
`Cello.chamber(bow_texture=0.)` retains just the new body and contact.
The stopped and chamber presets default to no vibrato. Pass the desired
depth explicitly.

To combine the new body with the open-string response, use
`Cello.open_strings(cello_model="chamber", bow_texture=1.)`. The new
friction model uses `bow_noise=.025` and no extra lowpass by default.
Other open-string settings retain their original noise controls.

## Measuring a held note

```python
from notes.ears import measure_bow_texture

def inspect_tone(wave, sample_rate, midi):
    data = measure_bow_texture(wave, sample_rate, midi)
    return data.level, data.pitch, data.movement_db, data.friction_db
```

Select at least one steady second of a known note, MIDI 36–105,
recorded in mono at 22.05 kHz or above. The centre second is analysed
at 24 kHz with 84 ms windows every 5 ms. Multiple peaks estimate pitch.
The motion triples give the standard deviation, median absolute change
over 20 ms and median absolute change over 120 ms. Pitch uses cents.
Level and relative energy above 2.5 kHz use dB. Intentional vibrato and
dynamics contribute to the measurement.

`movement_db` gives the standard deviation of each harmonic's level
relative to simultaneous total power. A line with median level below
−42 dB returns `None`. `friction_db` measures energy outside the
harmonic bands, corrected for the available bandwidth. It includes
room sound, noise, pitch motion and spectral leakage. An unresolved
band returns `None`. Do not interpret it as isolated bow noise.

## Measuring one reversal

```python
from notes.ears import bow_reversal

def shape_pair(music, wave, sample_rate, start, end):
    reversal = bow_reversal(wave, sample_rate, start=start, end=end)
    return music if reversal is None else music.rebow(**reversal.params())
```

Use a dry two-note exercise and bracket one change in seconds, leaving
at least 200 ms of steady audio on both sides. A robust fit compares
the observed 20 ms power envelope to a slowing and restarting bow with
a decaying quadrature component. The result gives `brake`, `recovery`,
`pause` and `residual_db`. A weak dip returns `None`. The reported
`center_s` is diagnostic. Applying the four controls keeps the notated
boundary and tempo, including when the renderer must shorten ramps to
fit the phrase. These values describe an acoustic contour. The fit
does not measure bow velocity directly.

## Listening and audit

[Tide Lines](../examples/tide_lines.py) has nine versions selected with
`NOTES_TIDE`. Compare `duet` and `previous` with room returns or `dry`
and `dry_old` without them. `surface` isolates the body and friction
change in the dry duet. Pairs `violin`, `violin_old` and `cello`,
`cello_old` retain the same timing in isolation. Pass
`--track cello --also-track violin` to [the comparison player](../tools/take_player.py).
Supply the duet first. Solo tracks must agree with their part in the
first score on the note clock, pitch and velocity.

[bow_texture_audit.py](../tools/bow_texture_audit.py) accepts a local
data folder, a group and `--out report.json`. Groups `violin` and
`bright` use the TU-Note and Good-sounds manifests of violin_audit.py.
Groups `cello` and `open` use the Good-sounds manifests of the cello
audits. The independent `solo` group uses the 136 sustained Karoryfer
files and a local index listing each basename and SHA-256. Its dynamics
p, mp, mf and f use nominal velocities .35, .50, .65 and .85. Pitch is
checked against the sustained signal. The SFZ mapping uses a shifted
octave convention, so its C1 sample sounds at MIDI 36.

Each model uses nominal pitch and three seeds. Errors are averaged
within recordings, then across recordings. Confidence intervals resample
whole pitches. A positive change favours the new model. Unsupported
reference lines are omitted. Missing synthesized lines contribute zero
movement and are counted separately. The test on the open strings has
four pitch clusters. These features cannot establish perceptual realism.

* [TU-Note Violin Sample Library](https://doi.org/10.14279/depositonce-6747),
  Henrik von Coler, Jonas Margraf and Paul Schuladen, CC BY-ND 4.0.
* [Good-sounds](https://zenodo.org/records/4588740), Oriol Romani Picas,
  Hector Parra Rodriguez, Dara Dabiri and Xavier Serra, CC BY 4.0.
* [Karoryfer and Bigcat cello](https://github.com/sfzinstruments/karoryfer-bigcat.cello/tree/6fd75fbfc1dbb3109bf26220ba1adea46188a18b),
  Karoryfer Lecolds and Bigcat Instruments, CC0.

Only scalar estimates enter the source models. No sampled waves, recorded
phases, estimated impulse responses or fragments of performances are
included in the renderer.
