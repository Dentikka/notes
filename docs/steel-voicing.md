# Steel-string voicing and directional strums

```python
from fractions import Fraction
from notes import Song, SteelGuitar, Track, cat, strum

c = (None, 3, 2, 0, 1, 0)
g = (3, 2, 0, 0, 0, 3)
line = cat(
    strum(c, 1, vel=.66, stroke="brush"),
    strum(c, .5, vel=.48, direction="up", stroke="quick"),
    strum(g, 2, vel=.71, stroke="brush", spread=Fraction(1, 8)),
)
song = Song(Track("steel", SteelGuitar.concert())(line), bpm=100, seed=412)
```

`SteelGuitar.concert()` builds on [the responsive preset](steel-motion.md).
It adjusts the radiation of a vibrating string according to frequency,
partial order, active length, wire and velocity. Separate controls affect
early brightness, loss and the late slope after 520 ms. The two vibration
planes retain their own tuning and the same-string legato mechanism. The
additional terms taper at high modal orders and frequencies. They describe
the combined sound of the string and box. They are empirical estimates,
not measurements of a physically isolated soundboard.

`strum` takes frets from low E to high E. Leave out a string with `None`.
A skipped internal string still takes time to cross. The default `even`
stroke keeps its previous timing, with a total width of 1/16 beat.

| Stroke | Default spread down / up, beats | At 100 BPM |
|---|---|---|
| `brush` | 3/40 and 3/40 | 45 and 45 ms |
| `quick` | 1/19 and 1/17 | 31.6 and 35.3 ms |

With either new stroke, contact spacing changes during the sweep. The first
sounding string stays on the beat. The last starts at `spread` and every
string stops at `dur`. A supplied spread replaces the default width. The
curve still follows the direction. Stroke accents use per-string source
gain around a common velocity. MIDI carries the timing and velocity.
The note IR additionally retains the gain and the acoustic response.
A single sounded string is treated as an ordinary pluck.

## Listening comparison

[Cedar Bridge](../examples/cedar_bridge.py) uses 28 bars in 7/8, grouped
3 + 2 + 2. `NOTES_CEDAR` selects `room`, `dry`, `old`, `body`, `sweep` or
`plain`. Compare dry with old for the combination, body with old for the
string and box, and sweep with old for the right hand alone.

The comparison player normally requires exact note timing. Its optional
`--sweeps` flag allows timing differences inside groups explicitly marked
with a unique `strum_group` on each stroke. Each group must use two to six
different strings in order, span at most a quarter of a beat and have a
shared end. The chord start, string order, note-offs, pitches, velocities
and ordinary note timings must still match between performances.

## Checks against recordings

```sh
python tools/steel_voicing_audit.py META_FOLDER notes.json --workers 4
python tools/strum_audit.py strikes.json chords.json --split test --workers 4
```

For the first command use the [Meta Steel Guitar v1.0.1](https://github.com/facebookincubator/Meta-open-sound/releases/tag/meta-steel-guitar-v1.0.1)
WAV archive (CC0) and its pitch index as used by `steel_motion_audit.py`.
The fit used 225 notes. The other 150 notes cover 18 pitches. Absolute
level error is measured at supported partials. Decay is relative to the
level at 130 ms. Missing reference windows do not contribute. The last
window at 2.70 s is present in 145 notes. Error in early decay fell from
4.33 to 3.78 dB and late decay from 8.11 to 6.70 dB. The improvement in
overall spectral shape is uncertain.

The second command takes a JSON array with one record per isolated chord.
Use 44.1 kHz mono WAVs. Paths are relative to the working directory.

```json
{"path":"takes/Am.wav","sha256":"<file hash>","split":"Test","label":"Am",
 "variant":1,"speed":"normal","direction":"down"}
```

The [Isolated Guitar Chords dataset](https://huggingface.co/datasets/severyn-k/isolated-guitar-chords)
by severyn-k (CC BY 4.0) provides chord names and groups of alternate
fingerings. The precise string assignments are estimated from sustained
spectral peaks. The same candidate is used in each comparison. The gap
between the best two scores is diagnostic, not a probability.
Only `normal` and `fast` strokes enter the audit. The slow takes showed
widely varying timing. The 288 eligible Train strokes were split by root
pitch class into calibration and development sets. The separate Test
comparison uses 23 normal downstrokes. The B minor test filenames were
inconsistent with the numbering protocol and were left out. No
independent upstroke test was available.

The tool holds one deterministic synthesized pluck per string, fret and
preset for the measurement window. It renders three controls (responsive,
concert with even spacing, concert with the new timing and pressure),
then adds the sweep response. It measures the first 140 ms separately
from the body. The decay score uses nine-band energy referenced to the
140–340 ms region. At seed 2401 the decay error fell from 3.81 to 3.04 dB.
Upper-band attack error fell from 6.96 to 6.01 dB. Sustained spectral
error rose from 4.18 to 4.29 dB. These results concern a specific
instrument, recording setup and estimated fingering. They do not prove
perceptual equivalence. The renderer never needs the recordings.
