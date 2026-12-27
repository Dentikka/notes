# Ride, crash and china cymbals

```python
from notes import Note, RockKit, Song, Track, place

kit = RockKit(cymbal_model="bronze", hat_model="plates")
part = place([
    (0, Note(51, .1, .7).param(ride_position=1.)),
    (.5, Note(51, .1, .5).param(ride_position=.55)),
    (1, Note(53, .5, .82).param(cymbal_choke=True)),
    (2, Note(52, .25, .66).param(cymbal_choke=True)),
    (3, Note(49, 1, .75).param(cymbal_focus=.15)),
], length=4)
song = Song(Track("kit", kit)(part), bpm=112, seed=334)
```

| Sound | GM key | Control |
| --- | --- | --- |
| `ride` | 51 | Bow by default |
| `ride_bell` | 53 | Bell by default |
| `crash` | 49 | Slower bloom at the edge |
| `china` | 52 | Shorter, lower metallic burst |

In the bronze model `ride_position` moves from 0 (bell) to 1 (bow).
It mixes the two excitations in power. This is an expressive coordinate,
not a measured distance. Strike velocity changes the colour before the
usual velocity gain. `tune` shifts resonances in semitones. `decay` scales
the ring duration. `cymbal_focus` ranges from 0 to 1 and shifts energy
toward the upper bands. Set it on RockKit or on an individual cymbal hit.
Use a smaller value on crashes if the ride needs more high frequencies.

Let several hits overlap freely, then set `cymbal_choke=True` on a stroke
to grab that plate at the end of its note gate. The hand damps previous
hits on the same plate over 75 ms. Bell and bow share a plate. Other
cymbals and later hits are unaffected. Put two independent rides on
separate tracks. A gate is in beats and follows tempo changes. MIDI
exports GM note numbers and timing. Use the JSON score for the position,
focus and shared grab semantics.

The original `RockKit()` ride and crash remain available. The additional
bell and china have shorter tail budgets on that kit. `DrumKit` gives the
new GM keys its own electronic voices. The new acoustic controls belong
to `RockKit`.

## Measurement

A generated inverse FFT sums a dense field and stable inharmonic resonance
families. The short stick contact, delayed wash and slower modes have
independent gains and losses. Each strike has a fresh random excitation.
Only scalar parameters enter the renderer. There are no recorded strikes,
measured phases or recorded impulse responses in the instrument.

`tools/cymbal_fit.py` fits ten broad frequency bands on 15 isolated
[MuldjordKit](https://github.com/freepats/muldjordkit) hits by Lars Muldjord
(CC BY 4.0, samples provided by DrumGizmo.org, FreePats edition).
The same controls were tested on 27 further hits and on 22 left-side
cymbal hits. `tools/cymbal_audit.py` compares the original voices, their
duration-adjusted variants and the new synthesis. It reports both full and
high-pass energy times. The analysis uses a shared high-pass at 120 Hz
for spectral and envelope comparisons because the recordings have a
persistent low component near 75 Hz. It retains raw energy-time results.

The bright end of `cymbal_focus` was informed by broad spectral differences
on the 16-inch cymbal in [ColomboADK](https://github.com/freepats/colomboADK)
by Marcos Guglielmetti, FreePats edition (GPL v2 or later with exception).
That library lists processed recordings of two crashes. The control was
also checked on the 20-inch cymbal. The same setting did not suit its
edge crash. The measurements do not identify the microphone or processing
chain separately from the instrument.

`examples/brake_lights.py` accepts `NOTES_BEAT=legacy`, `bronze` or
`focused` for the matched short passage. `drums` plays the full kit,
and `band` adds bass.
