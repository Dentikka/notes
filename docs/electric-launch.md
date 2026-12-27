# Electric guitar contact and pickup calibration

```python
from notes import Cabinet, Note, SingleCoilGuitar, Song, Track, TwoStageDrive, cat

voice = SingleCoilGuitar.flex_pick(
    amplified=False, sympathetic=2., sympathetic_model="extended", pick_return=.34
)
fx = (TwoStageDrive.rodent(input_db=-37.), Cabinet(model="combo", room=0.))
line = cat(
    Note(58, .48, .63).param(string=3, pick_lead=.018),
    Note(60, .51, .68).param(string=3, legato=True),
    Note(65, 1.15, .78).param(string=2, vibrato=.08, vibrato_delay=.29),
)
song = Song(Track("lead", voice, fx=fx)(line.shift(.25)), bpm=80, seed=565)
```

[The Faint Light score](../examples/faint_light.py) compares the electric
guitar with and without a grand piano. Use `NOTES_LIGHT=duet` or `previous`
for the two ensembles. The isolated takes are `lead`, `old`, `modes` (new
string, no preparation), `wide`, `clean`, `clean_old` and `neck`. Only the
last requires `NOTES_LIGHT_PROFILE`, a path to fitted layouts including
the Fender Strat Clean Neck SC profile.

## Signal path

- `flex_pick(wide=False)` starts with the [Round or Wide source](electric-harmonics.md).
  The factory sets `pick_model="flex"`, `pick_lead=.04` and the secondary
  polarization weight to .08 for Round or .12 for Wide. The default Round
  and Wide constructors retain their previous sound.
- The model adds a decaying correction to pressure and changes partial
  rotation and relaxation as a function of string, harmonic number, fret
  and frequency. The phase correction vanishes at the fundamental and
  tapers with spatial order. Per-note stiffness suppresses the extra
  angular-velocity correction. Residual decay stops accumulating after
  440 ms. Existing sustain, tuning and unison behavior then continue.
- `pick_lead` controls the maximum preparation in seconds, from 0 to .04.
  Notes may shorten it. The prefix contains a brief synthetic deflection,
  flexing string modes and band-limited friction scaled by the strike.
  The mixer passes it through the pickup and amplifier without changing
  the event time, bend, gate or MIDI. At beat zero it is clipped to the
  score boundary. For a first audible preparation, leave a short rest.
- `contact=0`, legato and palm muting omit the prefix. The palm model is
  independent. `voice()` renders only the body. `voice_with_lead()` gives
  both components. The same seed gives the same body with either method.

## Calibration from isolated direct notes

Use separate fit and evaluation JSON arrays with 44.1 kHz mono PCM WAVs.
Paths resolve from the working directory. String 1 is high E. This fitter
accepts frets 0–12. Record at least three strings and three frets for each
setup. One record has this form.

```json
{"profile":"bridge A","layout_site":"bridge","wide":true,"string":4,
 "pitch":54,"fret":4,"member":"D4.wav","path":"notes/D4.wav",
 "sha256":"<SHA-256 of the entire file>"}
```

Choose `neck`, `bridge` or `mixed` for `layout_site`. Keep that and the
boolean `wide` consistent within each profile. The audit rejects exact
recording overlap. Keep frets disjoint as well.

```sh
python tools/pickup_layout_fit.py fit.json profiles.json
python tools/electric_launch_audit.py scores.json --transfer test.json --profiles profiles.json --workers 3
```

```python
import json
from pathlib import Path
from notes import SingleCoilGuitar

p = json.loads(Path("profiles.json").read_text())["profiles"]["bridge A"]
guitar = SingleCoilGuitar.flex_pick(wide=p["wide"], layout=p["layout"])
```

The optimizer fits twelve bounded numbers per setup to normalized harmonic
levels. They control the effective pickup centre and separation, contact
point and width, notch floor, movement with fret, spectral tilt, roll-off,
high-frequency balance, two loss terms and early brightness. The fitted
distances are response parameters. They do not measure a specific guitar's
physical dimensions. All values serialize in the score. Rendering requires
no reference WAVs, sampled impulses or recorded phase sequences.

## Evidence and limits

The [ToneTwist AFx dry input](https://zenodo.org/records/10455730) and
[Rodent](https://zenodo.org/records/10796378) and
[Drop Kick](https://zenodo.org/records/10794776) captures are by Marco
Comunità, CC BY-NC 4.0. Only isolated IDMT-GTR2 strokes were measured.
Each source used 66 even-fret notes for fitting, 24 for development and
36 on frets 3, 5, 7, 11, 15 and 19 for evaluation. These positions also
appeared in earlier engine audits. The reference pickup settings are unknown.

```sh
python tools/electric_launch_audit.py round.json --rodent RODENT_DIR --drop DROP_DIR --workers 3
python tools/electric_launch_audit.py wide.json --wide --rodent RODENT_DIR --drop DROP_DIR --workers 3
```

At seed 919 the six hardware settings were averaged within each note.
The error measures below are absolute dB differences at the pedal output.
The peak is relative to the body of the note.

| Measure | Previous | New modes only | Modes and preparation |
|---|---:|---:|---:|
| Peak of first 15 ms | 1.84 | 1.89 | 0.69 |
| First six harmonics | 4.81 | 4.17 | 4.17 |
| 24-band shape | 3.11 | 2.91 | 2.91 |
| Upper-band envelope modulation | 3.89 | 3.60 | 3.60 |

Preparation improves the peak on 69 of 72 positions. The 95% resampling
interval grouped by fret for modulation improvement includes zero. These
statistics do not prove that the perceived buzz has gone away.

The second check uses [IDMT-SMT-GUITAR](https://zenodo.org/records/7544110),
Fraunhofer IDMT, CC BY-NC-ND 4.0. The uncalibrated source was first measured
on all 312 isolated notes. Then four layouts used frets 0/4/8/12 for fitting
and 2/6/10 for development. On the 144 odd-fret recordings, calibration
reduced the mean clean harmonic error from 5.85 to 3.88 dB and spectral error
from 4.21 to 3.40 dB. The peak error changed from 1.90 to 1.92 dB. Through
the same software pedal on both sides, the harmonic error changed from
5.64 to 5.13 dB. The mixed pickup alone regressed slightly on this measure.
This is a position-transfer comparison on familiar instruments. No paired
hardware captures were available for the second check.
