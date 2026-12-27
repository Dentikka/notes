# Palm timing and sympathetic strings

The [Side Street trio](../examples/side_street.py) places a short electric
melody against steel guitar and bass. All three instruments can respond to
activity on other strings within their own track.

```python
from notes import Cabinet, Note, SingleCoilGuitar, Song, Track, place

pickup = SingleCoilGuitar.nickel_neck(
    amplified=False, palm_timing="gate", sympathetic=1.,
)
part = Track("electric", pickup, fx=(Cabinet(model="practice", room=0.),))
music = place([
    (0, Note(45, 2, .53).param(string=5)),
    (.5, Note(64, .24, .69).param(string=2, palm_mute=True)),
    (1, Note(67, .52, .66).param(string=2, palm_mute=True, damp_strings=(5, 6))),
    (2, Note(69, 1.4, .76).param(string=1, vibrato=.08)),
])
song = Song(part(music), bpm=106, sample_rate=44100, seed=616)
```

## Stopping notes

The nickel neck preset includes the contact model. It uses separate pick
positions and losses for ringing and muted notes. Its clean output level
depends on the playing technique. Set track gain to balance this source
with other instruments. The optional `treble_sustain` control ranges from
0 to 1 and affects the late upper partials of ringing notes on strings 1–3.

On a muted nickel note, `palm_timing="fret"` follows the string and fret.
With `"gate"`, the onset and rate of damping depend on the written duration,
including tempo changes. The model limits the timing calculation to 40–800 ms
while preserving the actual note length. A per-note choice overrides the
instrument setting. An explicit `palm_close` in seconds takes priority and
selects the original absolute-time pressure ramp. `mute_decay` replaces
the initial T60. `palm_pressure` scales the losses in either mode.

## Bridge coupling

Set `sympathetic` between 0 and 3 on `SingleCoilGuitar`, `SteelGuitar`,
[`ClassicalGuitar`](classical-guitar.md) or `BassGuitar`.
Zero is the default. Start at 1 for a quiet response. The
mixer drives the first three modes of each free string from pluck impulses
and ongoing string motion before amplification. The modes use the score's
A4 tuning. Render a track to hear them. Calling `instrument.voice()` alone
renders an isolated string.

String numbers run from high to low, 1–6 for guitar and 1–4 for bass.
Explicit numbers give the mixer the intended fingering. Otherwise the bank
uses the highest open string that can sound the pitch. A played string
leaves the bank while occupied. `damp_strings=(5, 6)` also stops earlier
notes on those strings, even if `sympathetic=0`. Use a zero-velocity note
as a silent hand gesture. Lifting a mute does not restore old vibrations.
Use separate tracks for separate physical instruments.

## Measurement limits

[Guitar-TECHS](https://zenodo.org/records/14963133) P2 supplied the
isolated nickel notes. The gate fit uses the first four partials, with
separate terms for the DC offset, drift and mains frequency. The fit
excludes MIDI gates below 85 ms because brief triggers can represent much
longer audible notes, especially on the lowest string. Evaluation includes
these short gates. See [string_stop_audit.py](../tools/string_stop_audit.py).

[open_string_audit.py](../tools/open_string_audit.py) also compares
[IDMT-SMT-Bass](https://zenodo.org/records/7188892) and
[Meta Steel Guitar](https://github.com/facebookincubator/Meta-open-sound/releases/tag/meta-steel-guitar-v1.0.1).
Energy near open-string frequencies can include noise or body resonances.
The bank is a one-way approximation. It does not recover the precise
fingering or hand contact of the original players.
