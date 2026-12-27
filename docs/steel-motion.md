# Steel-string motion and connected notes

```python
from notes import Note, Song, SteelGuitar, Track, place

voice = SteelGuitar.responsive(sympathetic=.45)
melody = place([
    (0, Note(59, .49, .72).param(string=2)),
    (.5, Note(62, .49, .68).param(string=2, legato=True)),
    (1, Note(60, .95, .7).param(string=2, legato=True)),
])
song = Song(Track("steel", voice)(melody), bpm=98, sample_rate=44100)
```

The preset builds on the prepared pick contact. The earlier constructors
and their serialized defaults remain available. String 1 is high E and
6 is low E. Use frets 0 through 20 in standard tuning.

## What changes

* With `pluck_model="finite"`, the pick contacts a small region of the
  vibrating string. Averaging the excitation across the region softens
  the zeros that move with the fret. The preset's open-length pick
  position is 0.1917. The string and touch adjust the first seven
  partials and the upper group.
* The `tension` multiplier (0 to 2) controls a short pitch elevation
  that relaxes with two time constants. The model varies each amplitude
  with the string and touch. The pitch changes add to any slide, bend
  or vibrato before integration. The score determines the sustained
  pitch. Legato notes skip the new pluck and its tension transient.
* The `loss_amount` multiplier (0 to 1) adjusts the prompt and slow
  decay separately for each string and partial group. A setting of zero
  keeps the previous losses. Both multipliers can also be set per note.
* `linked_stops=True` carries the phases of both vibration planes by
  partial order across consecutive notes explicitly assigned to the
  same string. Mark the destination with `legato=True`. The two stops
  overlap for up to 9 ms with a complementary fade and a bounded level
  correction. The source can span a gap of up to 25 ms. A normal pick,
  an intervening hand stop or a longer rest breaks the link. Keep
  `damp_replucks=True`. Links are local to the track and follow tempo.
  The written gates and exported MIDI stay unchanged.

## Measure a pluck

```python
from notes import Note
from notes.ears import pluck_motion

def match_attack(audio, sr, pitch, string, velocity):
    motion = pluck_motion(audio, sr, pitch)
    fast = motion.attack_cents_for(string, velocity)
    note = Note(pitch, 1, velocity).param(string=string)
    return note if fast is None else note.param(attack_cents=fast)
```

Use one clean, known note with no deliberate bend, slide or vibrato.
Input is mono or channels-first stereo with a short lead-in. Allow at
least 400 ms after the attack. The detector starts on the first 1 ms
frame exceeding 35% of peak RMS within the first half-second. It tracks
the strongest supported lines among the first eight partials. Each
partial uses its own frequency at 330 ms as a tuning reference. The
window must have a sufficiently strong spectral line. Inadequate input
raises `ValueError`. Missing time points are `None`.

`attack_cents_for` fits one early component in the range 0 to 9 cents
while leaving the slow component at its string-specific value. Use
`SteelGuitar.responsive()` with the default `tension=1`. Explicit
`attack_cents` values from 0 to 12 are accepted before the overall
tension multiplier and quiet-note scaling. Alternatively, `tension_for`
estimates the global multiplier and affects both components. The two
fits are alternatives. Both return `None` if too few early measurements
are supported. Neither transfers waveform samples or phase.

## Listening

[Willow Lane](../examples/willow_lane.py) is an original 32-bar solo.
Set `NOTES_WILLOW` before rendering. The first six takes share the same
score events and tempo map.

| Take | Sound |
|---|---|
| room | Responsive plus sympathetic strings, phrase gain and room |
| responsive | Full dry preset |
| previous | Earlier prepared plucks |
| motion | Earlier plucks plus tension relaxation |
| touch | Finite pluck and revised losses, independent attacks |
| separate | Responsive with the same-string links disabled |
| exercise, control | Same four phrases, with and without links |

## Reference checks

[Meta Steel Guitar v1.0.1](https://github.com/facebookincubator/Meta-open-sound/releases/tag/meta-steel-guitar-v1.0.1)
is the CC0 source for fitting. The calibration uses 225 individual
plucks and leaves out 150 on 18 distinct pitches. The separate
[2017 Martin HD28](https://github.com/sfzinstruments/Discord-SFZ-GM-Bank/blob/7a9c478fe331f94f246d33332f0adedb25bbbe27/Discord%20GM/Melodic/026-Acoustic%20Guitar%20%28steel%29.sfz)
by Jeff Learman (CC0) has one dynamic layer. Its test assumes velocity
0.63 and the highest playable open string for each note.

```shell
python tools/steel_motion_audit.py META --out test.json
python tools/steel_motion_audit.py MARTIN --martin --out martin.json
```

The first folder needs `steel-v1.0.1.zip` and `steel-index.json` from
the [steel calibration](../tools/steel_audit.py). The second contains
the 15 individual MartinGM2 WAVs. The default comparison uses three
seeds. Absolute partial levels depend on recording gain. The relative
measure cancels the shared gain per frame. Decay is compared to the same
partial at 59 ms. The raw pitch error excludes the anchor and averages
the other supported times. Reported paired intervals resample complete
MIDI pitches, retaining each string and dynamic layer. Positive differences
favour the second column. The assisted and attack-fit comparisons use
the observed early pitch trajectory. Keep these separate from playback
using only the written parameters. Isolated plucks cannot establish
the quality of fretting transitions.
