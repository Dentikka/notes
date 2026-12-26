# Pitch and touch profiles

`SpectralBank` is an experimental additive instrument. It supports the same
pitch contours and release model as [SpectralTone](spectral-tone.md). Its
score stores scalar magnitudes, frequency ratios, noise ranges and envelope
times. Oscillators and noise are generated when each note plays. No recording,
measured phase or recorded impulse response is needed by the renderer.

Each velocity row has one profile per pitch, ordered low to high. Rows must
share the pitch axis, harmonic indices, time knots and noise bands. Use
equal-duration input and a fixed knot grid for compatible profiles.

```python
from notes import Note, Song, SpectralBank, Track

# These are SpectralProfile instances from the analysis stage.
bank = SpectralBank(layers=((soft_low, soft_high), (firm_low, firm_high)),
                    velocities=(.45, .85), formant_mix=.8, output_lowpass=5200.)
song = Song(Track("lead", bank)(Note("D3", 2, .65).bend(1., .15, .2)))
```

Pitch and velocity select up to four neighbours at note onset. Interpolation
uses linear weights in MIDI pitch and velocity, geometric means for component
frequency ratios and weighted powers for magnitudes. Outer coordinates clamp
to the closest timbre. The oscillator pitch and velocity gain still follow the
score. Bends change oscillator frequencies without reselecting a profile.

* `formant_mix` blends the higher partials with power interpolated at absolute
  frequencies, preserving total tone power per knot. It leaves the fundamental
  alone and gradually increases the fixed-frequency contribution from 300 to
  800 Hz. Zero keeps harmonic-index interpolation.
* `output_lowpass` applies four biquads forming an eighth-order Butterworth
  response after summation. The cutoff is in Hz and limited by the engine's
  45% sample-rate ceiling. None disables it.
* `unison_gain` sets the partner amplitude relative to each oscillator (0–1,
  default zero). The partner has its own generated phase and follows the same
  bends, detuned upward by `unison_cents` (0–50, default 4). Noise is unchanged.

## Reproducible bridge guitar example

Use separate JSON arrays for training and held notes. Each item needs a local
isolated note path, its SHA-256, an id, MIDI pitch, numeric velocity and
expected frequency in Hz. Test items also need the physical guitar string
(1 for the high E). Provide an optional onset offset in seconds via
`analysis_start`. Training needs four seconds of mono or stereo audio per
anchor. Choose disjoint pitches and recordings before fitting.

```sh
python examples/bridge_bank.py train.json bank.json
python examples/bridge_bank.py held.json bank.json --evaluate comparison
python examples/bridge_bank.py held.json bank.json --evaluate controls --detail
python -m notes.cli render examples/bridge_bank.py -o amp --spectrogram
NOTES_BRIDGE_BANK=bank.json python -m notes.cli render examples/bridge_bank.py -o bank --spectrogram
```

Evaluation optionally takes `--checkpoint` with the local MERT directory.
The standard comparison includes an amp, a cabinet correction, nearest
anchor, power interpolation and fixed-frequency blending. The detail run
compares the two physical controls with fixed-frequency blending, a 5.2 kHz
lowpass and a detuned partner added after selecting the filtered setting.
Use the unmodified fitted bank as the evaluation input. For the filtered
demo set `formant_mix` to 0.8 and `output_lowpass` to 5200 in a copy of the
bank JSON. The CLI demo uses the ordinary amp when the environment variable
is absent. The score JSON embeds the numeric bank for later rendering.

Every evaluation voice uses the supported reference pitch from a 0.9-second
prefix. One RMS match at 0.1–0.3 seconds applies to all comparison windows.
Consequently this checks relative timbre and decay, not absolute note levels,
velocity calibration or intonation. The bridge example uses processed
single-note targets. It cannot infer string-dependent fingering, palm muting,
stereo ambience or nonlinear interactions between simultaneous notes.

## Guiding an existing guitar track

`SpectralGuide` is an optional track effect. It keeps the carrier's normal
voice sum, pickup, distortion and cabinet. The same events drive a silent
bank at the same time. Its magnitude spectrum determines dynamic EQ gains.
Only the carrier's complex spectrum is resynthesized. A silent carrier stays
silent. Place this effect before the track's spatial effects.

```python
import json
from pathlib import Path
from notes import ElectricGuitar, SpectralGuide, Track
from notes.engine import build_instrument

bank = build_instrument(json.loads(Path("filtered.json").read_text()))
lead = Track("lead", ElectricGuitar(), fx=[SpectralGuide(bank=bank)])
```

The offline processor uses overlapping Hann windows near 46 ms, a quarter
window stride and Gaussian smoothing (55 Hz and two strides). It compares
power normalized per frame. The default amount is .75 with a 12 dB limit
in either direction per bin. This limit does not bound peak levels. Both
channels share the same gains. Missing guide energy leaves the carrier
unchanged. A missing bank or zero amount bypasses the extra synthesis.
Calling an active effect outside the mixer requires an aligned channels-first
`guide=` array. The processor can smear a transient slightly in time.

For the example, use the filtered bank JSON described above. The first
command compares the raw and EQ-corrected amp paths with and without the
guide and also renders the bank by itself. The second runs the DSL demo
using an uncorrected amp followed by the guide.

```sh
python examples/bridge_bank.py held.json filtered.json --evaluate guided --guided
NOTES_BRIDGE_GUIDE=1 NOTES_BRIDGE_BANK=filtered.json python -m notes.cli render examples/bridge_bank.py -o lead --spectrogram
```
