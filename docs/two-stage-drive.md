# Two-stage guitar drive and open strings

```python
from notes import Cabinet, Note, SingleCoilGuitar, Song, Track, TwoStageDrive

source = SingleCoilGuitar.round_pick(amplified=False, pick_return=.36,
    sympathetic=2., sympathetic_model="extended")
fx = (TwoStageDrive.rodent(input_db=-35.), Cabinet(model="combo", room=0.))
lead = Track("lead", source, fx=fx)
a = Note(69, .95, .75).param(string=2, slide=-2., slide_time=.10)
b = Note(65, .95, .64).param(string=3, vibrato=.08, vibrato_delay=.21)
song = Song(lead(a | b.shift(1)), bpm=94, sample_rate=44100)
```

With built-in amplification, pass the pedal as `drive_stage` to
`ElectricGuitar` or `SingleCoilGuitar`. With a separate effects chain use
`amplified=False` as above. Sum the strings before the pedal so the nonlinear
stages respond to the whole chord.

## Controls

* `TwoStageDrive.rodent("mild" | "normal" | "hard")` selects distortion
  positions 3, 5 or 10 in normal mode. The filter remains at 5.
* `TwoStageDrive.drop_kick("normal" | "soft" | "tense")` selects the switch
  position with tone and gain at 5. The corresponding line captures have
  inverted polarity. Override `polarity=1` when needed for a parallel mix.
* Set `input_db` for the overall amount of drive. The factory default of
  zero corresponds to the level used in the hardware comparison.
  `first_gain_db` and `second_gain_db` control saturation independently.
  The first output charges a lowpass at `coupling_hz`. The amount removed
  before the second stage is `coupling`. The `parallel` path adds filtered
  preamp signal at the second output. `trim_db` changes the level after
  clipping. All controls are stored in the score.
* Input and output EQ use first-order shelves. The specified gains act
  below the respective corners. The effect oversamples the complete
  signal path four times, retaining filter state between blocks and
  integrating the second nonlinearity over the oversampled cell.
  Different channels keep independent histories.
* `sympathetic_model="extended"` is an option on the round and wide
  pickup profiles. Set `sympathetic` above zero to hear it. Each pluck
  excites up to ten dispersed modes on each idle string, with a different
  strength for every pair of strings. The weak continuous drive is
  strongest near matching pitches. A stopped string cannot ring freely.
  Use `damp_strings=(5, 6)` to quiet both low strings for the duration
  of a note. Legato transitions add no new pick impulse.

The model uses scalar fits to one setting per position. It does not specify
the physical circuit topology. The extended string model estimates a
one-way transfer through the bridge. Its loss rates and signs are model
choices. It adds no mains signal or recorded audio.

## Listening

[Crimson Bay](../examples/crimson_bay.py) has nine takes. Select a take
with `NOTES_BAY`. All use the same lead notes and speaker.

| Take | Pickup and drive |
|---|---|
| band | Full quartet with the new lead, delay, room and phrase gain |
| lead | Extended strings and two-stage Rodent, −35 dB into the pedal |
| old | Standard sympathetic strings at 1 and the original Rodent, −35 dB |
| bridge | Extended strings at 2 through the original Rodent, −35 dB |
| pedal | Standard sympathetic strings at 1 through the new Rodent, −35 dB |
| soft, tense | Extended strings and the two Drop Kick positions at −33 dB |
| hot | Same as lead at −21 dB |
| clean | Extended strings directly into the speaker |

## Measurement

[Dry with markers](https://zenodo.org/records/10455730),
[Harley Benton Rodent](https://zenodo.org/records/10796378) and
[Harley Benton Drop Kick](https://zenodo.org/records/10794776) are from
Marco Comunità's ToneTwist AFx collection, CC BY-NC 4.0.
Only the IDMT-GTR2 single notes were used. The additional dry instrument
is from [IDMT-SMT-GUITAR](https://zenodo.org/records/7544110), Fraunhofer
IDMT, CC BY-NC-ND 4.0. No recording is part of the simulator.

```shell
python tools/two_stage_audit.py RODENT --drop DROP --source round --out rows.json --summary report.json
```

The first directory contains the dry input as `clean.wav` and the
three normal outputs `D030.wav`, `D050.wav`, `D100.wav`. The optional
second directory has `normal.wav`, `soft.wav` and `tense.wav`. All are
unmodified 48 kHz float files. The audit verifies the hashes, locates
onsets on the dry channel and uses one offset per device setting.
The offsets for Drop Kick are −44, −43 and −44 samples in the order
above. The renderer never advances its signal. Use `--source wide` for
the second pass. With `--source external --external DIR`, use the
[standalone dry manifest](../tools/round_pick_audit.py) layout.

The optional `--controls` directory holds fits for the single-stage
comparison. It retains the pre- and post-filter topology. The second
nonlinearity and its interstage filter are absent. Calibration uses even
frets and development uses frets 1, 9, 13 and 17. Evaluation uses the
remaining six odd frets per string. Earlier pickup studies have used
these same recordings. The split tests the present changes.

The report distinguishes hardware response to recorded input from
end-to-end synthesis at nominal pitch and velocity 0.75. The latter uses
no phase alignment and has no samplewise error metric. The `between`
diagnostic averages two energy errors, below the fundamental and between
partials through order 4.4. It excludes bins near odd multiples of 50 Hz
through 550 Hz. This diagnostic can include unmodelled vibrations and
background noise. It is not a direct measure of preference.

Results are averaged over the three settings of each device within each
note. Paired 95% intervals resample complete string/fret pairs. The
instrument comparison includes the standard sympathetic model at 1 and
3, and the extended model at 2. Positive differences favour the latter
in those comparisons. All hardware errors refer to line signals before
the speaker. The artistic levels used in the music were chosen separately.
