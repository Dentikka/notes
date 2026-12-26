# Voicing the hammer piano

`VoicedPiano` uses the existing hammer simulation. Its optional table adjusts
the amplitudes of individual modes at readout and the overall voice gain.
An empty table produces the same samples as `Piano(model="hammer_damped")`.
The original Piano presets are unchanged.

```python
from notes import PianoAnchor, VoicedPiano

piano = VoicedPiano(
    times=(.025, .25),
    anchors=(
        PianoAnchor(60, .3, 0., ((1., -2.), (0., -1.))),
        PianoAnchor(60, .8, 0., ((0., 1.), (0., 0.))),
        PianoAnchor(72, .6, 0., ((0., 2.), (0., 1.))),
    ),
)
short = piano.attack_only()
```

An anchor contains an integer MIDI pitch, normalized velocity, gain in dB and
a matrix of dB corrections by time and harmonic number, starting at H1.
Up to 1024 distinct key and velocity pairs can share up to 32 time knots
and 32 harmonics. The gain and each correction are limited to ±24 dB.
Time is in seconds from note onset. Unspecified harmonics keep their gains.

The renderer interpolates in dB between velocities on each key, then between
keys, and converts the resulting knots to linear gains for the hammer engine.
The first and last time values hold outside the knot range. Velocity clamps
at the nearest measured endpoint on each key. Pitch corrections fade to zero
one octave outside the table. `voicing_amount` and `balance_amount` each range
from 0 to 1. Explicit partial gain curves take precedence over table voicing.
The overall gain includes the optional mechanical impact.

`attack_only(end=.095)` disables the table's overall balance gain and fades
the initial gains back to unity by 95 ms. The hammer and string states remain
unchanged. This limits the influence of unreliable decay estimates.

## Measuring an instrument

`examples/piano_voicing.py` accepts a JSON array with one record per isolated
pedal-off strike. Each needs `id`, `pitch`, WAV `path`, MIDI `midi`, and the
respective file hashes `sha256` and `midi_sha256`. Use 44.1 kHz PCM and paired
MIDI with one key held for at least 1.6 seconds and 250 ms of lead-in.

```sh
python examples/piano_voicing.py train.json attack.json --attack-only
python examples/piano_voicing.py held.json attack.json --evaluate scores.json
NOTES_PIANO_VOICING=attack.json python -m notes.cli render examples/piano_voicing.py -o voiced --spectrogram
```

For the comparison, omit the environment variable to render the same music
on the original hammer piano. The accompaniment is attenuated by 13 dB in
both versions. The fitted JSON contains numerical controls and the evaluation
offset. The renderer never needs reference audio or measured phases.

The example estimates eight peak levels in nominal harmonic bands and
downweights components near the background or weak in the source. It uses
the actual MIDI velocity and equal-tempered synthesis. The evaluation reports
level errors using one training offset, separately from spectral comparisons
normalized at 100–300 ms. A local MERT checkpoint is optional. Check the
reported ring-to-background margin before interpreting quiet tails.

On six additional Disklavier strikes the short version improved MERT attack
similarity on six and spectral convergence on four. Both C5 spectra worsened.
The full table increased average level error on these strikes. Neither mode
has demonstrated consistent realism across pianos or keyboard registers.
