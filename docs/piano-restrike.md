# Piano restrikes

```python
from notes import Note, Piano, Song, Track, place

piano = Piano.grand(register_model="balanced", damper_model="graded",
                    key_return=1., restrike=1., repetition_damping=1.)
passage = place([(i/4, Note(62, .12, .68)) for i in range(8)])
song = Song(Track("piano", piano)(passage), bpm=106, sample_rate=44100)
```

Both coefficients range from zero to one and default to zero. They require
[graded damping](key-lift.md). Each track owns its hammer history. Keep two
hands on the same track when they play the same physical key.

## What changes

* `restrike` feeds the residual velocity and displacement of a key's string
  modes into its next hammer contact. At 1, the contact feels the full
  estimated motion. At 0, each strike starts from rest. Earlier tails remain
  in the mixer. The new voice contributes only the additional motion.
* `repetition_damping` shortens the contact lag of a returning damper when
  another strike follows within 170 ms of physical key release. Preparation
  is strongest at a gap of 74 ms. It tapers off at both ends of the damped
  register and on light touches. It leaves continuous full pedal, ties,
  attack times, note lengths and the last release in a run unchanged.
* The existing `repeat_lift` option lets later presses lift a damper. It is
  independent of these two controls and stays off in the comparisons.

The integrator advances the pre-existing free vibration separately during
contact. For strikes on moving strings, the mean contact force comes from
the change in elastic potential of the compressed felt. This accounts for
work exchanged during a step, including an impact that starts partway
through it. Model state lives in memory for one render. No sampled sound,
measured phase or recorded impulse response participates.

The shared state approximates the unison as a single projected displacement
and velocity per partial. Individual strings are not integrated separately
during contact. A second attack before the previous hammer separates gets
no contribution from that collision. Audio gain, EQ, room effects, bridge
readout gains and channel faders have no mechanical feedback. Repetition
damping is a score-dependent model of preparation with a known next onset.
It does not estimate finger travel from recorded audio.

## Examples

[Swifts](../examples/swifts.py) is a 29-bar caprice in 5/8. Select a take
with the `NOTES_SWIFTS` environment variable.

| Take | Hammer feedback | Early damper | Other |
|---|---|---|---|
| room | full | full | room and phrase gain |
| both | full | full | dry |
| original | off | off | dry |
| contact | full | off | dry |
| return | off | full | dry |
| exercise | full | full | four short groups |
| control | off | off | same four groups |

## Reference comparison

Use only the isolated RE, TR1 and TR2 exercises from
[MAPS, MIDI Aligned Piano Sounds](https://doi.org/10.5281/zenodo.18160555)
by Valentin Emiya, Nancy Bertin and Roland Badeau (CC BY-NC-SA 2.0 FR).
The close and ambient recordings are from the same Disklavier.
Put each WAV and MIDI pair in `REF/ENSTDkCl/ISOL/RE` or the corresponding
microphone and exercise directory. A flattened layout without ISOL also works.

```shell
python tools/restrike_audit.py REF --split test --out repeat.jsonl
python tools/restrike_report.py repeat.jsonl --reference REF --out repeat.json
python tools/restrike_audit.py REF --split test --trills --out trills.jsonl
python tools/restrike_report.py trills.jsonl --reference REF --out trills.json
```

Each RE file accelerates across 15 strokes. TR1 and TR2 alternate keys one
or two semitones apart for 30 strokes. The test split uses root MIDI numbers
with residues 1 or 4 modulo five. The other trill pitch may have appeared
in the calibration exercises. Development uses residue 3, fitting uses 0
and 2. Earlier parts of the piano may have used other splits.

The audit uses all MIDI onsets without moving them. It compares each
model with the recorded attack levels, contrast with the preceding gap
and change in relative power over twelve bands. Positive gap contrast
is capped at 45 dB. The primary level reference is the first attack on
each key. A supplementary check centres each pitch on its median across
the exercise, including that first strike. This reduces dependence on
the first analysis window. The optional reference check flags a first
level less than 12 dB above the background or a rise later than 35 ms.

The report averages absolute errors per exercise, then across exercises.
It gives paired 95% intervals by resampling root pitches, retaining all
microphones and velocities on each selected pitch. Positive differences
favour the combined model. Reports keep weak and late strikes in the score.
They rank remaining mismatches separately for each measurement. A smaller
error for one feature does not establish a perceptual preference.
