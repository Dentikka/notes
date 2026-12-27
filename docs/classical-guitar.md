# Classical guitar

`ClassicalGuitar` generates nylon-string modes, finger or pick contact,
body resonances and optional stereo radiation. All sound comes from
analytic oscillators, filters and seeded noise. The original waveguide
instrument remains available as `NylonGuitar`.

```python
from notes import ClassicalGuitar, Note, Song, Track, place, strum

voice = ClassicalGuitar(register_balance=.7, sympathetic=.4)
a = Note(64, .86, .60).param(string=1)
part = place([
    (0, a.param(technique="finger")),
    (1, a.param(technique="pick")),
    (2, strum((None, 0, 2, 2, 1, 0), 2, vel=.53, spread=.07)),
])
song = Song(Track("nylon", voice)(part), bpm=82, sample_rate=44100)
```

## Playing controls

- `technique="finger"` plays with the finger. `"pick"` switches to a
  plectrum. Both work on the whole instrument and on individual notes.
  At velocity .60 the two have similar overall level and different
  upper partials. A firm pick is anchored at .90. Only one measured
  finger dynamic was available, so its velocity response is extrapolated.
- `pick_position` is the fraction of open string length measured from
  the bridge. `pick_hardness` controls the slope across harmonics.
  `contact` adjusts the separate body pulse and friction. `pick_lead`
  sets preparation time in seconds, up to 35 ms. The mixer clips any
  prefix before beat zero. The main release stays on the score grid.
- String 1 is high E and 6 is low E. Use explicit strings for chord
  shapes, overlapping notes and automatic damping at the next stroke.
  Frets 0–18 are calibrated, also fret 19 on both E strings. Automatic
  fingering chooses the highest open string that reaches the note.
  The position curve holds its endpoints beyond the fitted range.
- `legato=True` suppresses contact and softens the onset. Bends,
  slides and vibrato change the string oscillator clock. The low air
  and top modes stay at fixed frequencies.
- `register_balance` interpolates from the fitted level differences (0)
  to a more even melodic register (1). `ClassicalGuitar.soft_pick()`
  combines the latter with hardness .12 and contact .25.
- `width=0` keeps a mono guitar. At 1, `ClassicalPair` adds a
  frequency-dependent side signal after summing the strings. Summing
  the channels with constant-power normalization restores the center
  at neutral pan. `sympathetic` optionally excites idle strings.
  Use `damp_strings` to stop them. See [string interaction](plucked-strings.md).

## Detecting the stroke

`notes.ears.nylon_touch(audio, sr)` estimates the nearest of the three
reference layers. The input must be an isolated pluck, mono or
channels first at 24–192 kHz, with at least 300 ms after the attack.
The onset should be in the first 200 ms. Supply both `pitch` (MIDI)
and `string` when known. The discriminant margin describes separation
of the two highest scores. It is not a probability. The returned
velocity is the synthesis anchor, not a measured physical force.

```python
from notes.ears import nylon_touch

def reconstruct_touch(audio, sr):
    hit = nylon_touch(audio, sr, pitch=62, string=2)
    return Note(62, 1, hit.velocity).param(string=2, **hit.params())
```

The [audit](../tools/nylon_audit.py) measures isolated notes. Of 108
held notes from Meta, audio alone separated finger from pick on 98 and
identified the three layers on 90. With known pitch and string the
three-layer count was 97. Other guitars, microphones, room effects and
overlapping notes can change the decisions. The [stereo check](../tools/nylon_stereo_audit.py)
compares the two channels to a simpler delayed-side model.

## Listening and sources

[Sunlit Stone](../examples/sunlit_stone.py) accepts `NOTES_STONE` values
`recital`, `finger`, `pick`, `old`, `steel` and `study`. The first five
share the same 195 notes. The steel take changes the MIDI program.
[Marina Steps](../examples/marina_steps.py) combines a soft-pick melody,
fingered chord strokes, electric bass and a drum kit.

- [Meta Nylon Guitar v1.0.1](https://github.com/facebookincubator/Meta-open-sound/releases/tag/meta-nylon-guitar-v1.0.1),
  CC0. All 348 WAVs were verified. The 186 calibration, 54 development
  and 108 test notes have disjoint MIDI pitch sets. Stored coefficients
  describe pressure, loss, contact, stereo energy and relative spectra.
- [FreePats Spanish classical guitar](https://freepats.zenvoid.org/Guitar/acoustic-guitar.html),
  CC0. A separate set of 38 in-range notes showed excessive body energy
  with the default finger voice. After examining this discrepancy,
  `soft_pick` was chosen on 18 even MIDI keys and checked on 20 odd ones.
  Fingering and technique are unknown. This is a follow-up on an already
  examined collection.
