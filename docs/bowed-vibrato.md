# Vibrato through a bow stroke

`Violin`, `Cello` and `BowedString` accept a `vibrato_profile` on the instrument
or note. Rows give the fraction of the held stroke, depth multiplier and
speed multiplier. Up to 32 ordered positions from 0 to 1 are supported,
with depth factors 0–4 and rate factors 0.1–4. A note can supply an empty
list to restore the previous fixed-rate vibrato and fade.

```python
from notes import Note, Song, Track, Violin

violin = Violin(vibrato=.20, vibrato_rate=5.3,
                vibrato_profile=((0., 0., .95), (.45, 1., 1.), (.8, .9, 1.04), (1., 0., 1.)))
line = (Note("A4", 1.5, .55) + Note("D5", 1.5, .68)).slur("rise")
song = Song(Track("lead", violin)(line), bpm=72)
```

In this example the peak excursion at 45% of the stroke is 20 cents.
The speed curve is integrated to maintain continuous phase. With a profile,
the default delay and fade are replaced by the curve. An explicit
`vibrato_delay` sets a silent interval for the modulation, in seconds.
The remaining gate spans the profile and the final values hold into release.
The note itself still sounds during the delay. A slur uses a single curve
for all connected notes with common parameters.

## Measurement

`notes.ears.vibrato.measure_vibrato` uses pitch tracking on an isolated
monophonic tone with a known register. It fits a sinusoid and linear drift
at 22%, 50% and 78% of the supplied interval. Rate and peak excursion are
withheld if fewer than 80% of frames support the pitch, the fitted frequency
hits a search boundary at 3 or 9 Hz, the excursion is below 2.5 cents or
the fit explains less than 55% of the variation after removing drift.
These guards can also reject irregular or weak expressive vibrato.

`examples/bow_vibrato.py` accepts a JSON array with local path, SHA-256
(`sha256`), instrument (`violin` or `cello`), note label (`note`) and MIDI
pitch (`pitch`). Verify the octave convention of each source before fitting.
Use `--shift` in semitones only for confirmed label offsets. The script trims
the active region using 20 ms frames and a threshold 18 dB below peak RMS.
Fit and evaluation must use separate manifests.

```sh
python examples/bow_vibrato.py train.json train-results.json --fit profile.json
python examples/bow_vibrato.py held.json held-results.json --evaluate profile.json
python -m notes.cli render examples/bow_vibrato.py -o baseline --spectrogram
NOTES_BOW_VIBRATO=profile.json python -m notes.cli render examples/bow_vibrato.py -o shaped --spectrogram
```

The duet needs both instrument entries. Calibration transfers only median
rates and depths. The comparison includes a fixed-rate control with the
fitted middle-window parameters and the previous onset envelope. An optional
local MERT directory can be supplied with `--checkpoint`. Different players
can require very different profiles, even for the same instrument.
