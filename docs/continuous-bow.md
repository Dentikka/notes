# Continuous bowing

`Music.slur()` marks contiguous notes for one bow on `Violin`, `Cello`
or the base `BowedString`. The score and MIDI keep each note and velocity.
The synth uses one attack and release, continuous oscillator phases, a
continuous noise stream and one vibrato clock. The body response follows
pitch, including transitions. Higher partials taper near the output band
limit according to their instantaneous frequencies.

```python
from notes import Cello, Note, Song, Track, cat

rise = cat(Note("C2", 1, .45), Note("E2", 1, .64), Note("G2", 1, .72))
fall = cat(Note("F2", 1, .59), Note("D2", 1, .48), Note("C2", 1, .4))
line = rise.slur("up", transition=.055) + fall.slur("down")
song = Song(Track("cello", Cello())(line), bpm=76, meter="3/4")
```

Give adjacent strokes and simultaneous voices distinct group names.
Rests break a group. Overlapping notes with the same group are rejected.
The transition is centred on the tempo-mapped boundary and capped at 40%
of each adjacent note on its side. The default total duration is 45 ms.
Durations up to one second are accepted. Short adjacent notes still cap
the transition to leave time at the target pitch.
Touch follows the same smooth curve as pitch and changes both level and
spectral tilt. Keep note parameters common throughout the stroke. Any time
points for expression and harmonic gain are relative to the entire stroke.
Do not combine a slur with independent pitch contours, slides or bends.
Other instruments do not interpret bow groups. The separate `legato`
duration modifier and the older per-note short attack remain available.

## Harmonic response

The optional `bow_response` parameter accepts up to 512 rows of MIDI pitch,
normalized velocity and one to 80 harmonic corrections in dB (±24 dB).
Require the same number of harmonics in every row. Each key can use its
own set of velocities. The engine interpolates in dB over touch then pitch,
fades the correction out four semitones beyond the table, and interpolates
linear gains between control updates about one millisecond apart.
Unlisted upper harmonics retain their previous levels. This scales the
harmonic source before body EQ. Bow noise is independent.

`examples/bow_response.py` measures the first 20 harmonic bands of
isolated sustained tones. Each input record needs file, sha256, pitch,
instrument (violin or cello), dynamic label, velocity, start and end in
seconds. Supply steady windows of 0.5–0.9 seconds. Hold out entire pitches.
The two outputs are numerical instrument specs and a per-note evaluation.
Supply `--checkpoint` with a local MERT directory to add embedding scores.

```sh
python examples/bow_response.py fit.json response.json
python examples/bow_response.py test.json response.json --evaluate scores.json
NOTES_SLURS=0 python -m notes.cli render examples/bow_response.py -o separate --spectrogram
python -m notes.cli render examples/bow_response.py -o slurred --spectrogram
NOTES_BOW_RESPONSE=response.json python -m notes.cli render examples/bow_response.py -o voiced --spectrogram
```

The comparison matches a supported fundamental and equalizes steady RMS.
Residual power between partials also includes frequency modulation and
window leakage. These tests cover tone colour on individual notes. They
cannot establish the realism of transitions, bow direction or string changes.

## Finger changes and glissando

The pitch movement and the brief loss of level can be set independently.
`dip_db` (0–24, default 0) applies a raised cosine attenuation in decibels
over `dip_time` seconds (up to 0.5, default 0.14). Both are centred on the
same boundary. The attenuation also respects the adjacent note durations.
Repeated pitches skip the dip. The sound is attenuated before body EQ.

```python
from notes import Note

pair = Note("E4", 1) + Note("A4", 1)
quick = pair.slur("change", transition=.010, dip_db=5.5, dip_time=.14)
slide = pair.slur("slide", transition=.400)
```

In `examples/violin_transitions.py` the original eight-bar demo accepts
`NOTES_VIOLIN_TRANSITION` values `slur`, `fast`, `finger` and `glide`.
The first three compare a 45 ms slur, a 10 ms transition and the same
10 ms transition with attenuation. Use the last for slow slides.

The audit in that example accepts a local manifest of isolated two-note
exercises using the [TU-Note Violin Sample Library](https://doi.org/10.14279/depositonce-6747)
by Henrik von Coler, Jonas Margraf and Paul Schuladen, performed by
Michiko Feuerlein (CC BY-ND 4.0). It reads the unmodified DPA recordings
and segmentation locally. Rows provide id, first and second pitch names,
interval, strings, articulation, dynamic, direction, audio and labels paths,
and audio_sha256 and labels_sha256. Evaluation saves only measurements.

`notes.ears.bow_transition.bow_transition` brackets the change with steady
flanks. A 24 ms normalized autocorrelation window moves in 1 ms steps.
The estimated width spans 15–85% of the change in pitch. A one-frame switch
can reflect a jump between correlation peaks. It cannot resolve the physical
finger motion to one millisecond. Dip depth is relative to the average of
the two steady levels in dB. It includes pitch-dependent differences in
radiation. The measured transition is distinct from the full hand-labelled
transient, which may contain a much longer settling period.

The quick setting was tested on violin fourths and fifths without vibrato.
It is optional. Its transfer to cello and smaller intervals is unverified.
