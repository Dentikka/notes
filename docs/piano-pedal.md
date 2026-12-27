# Piano key release and damper pedal

```python
from notes import Note, Piano, Song, Track, place

piano = Piano(model="hammer_damped", damper_model="felt",
              undamped_from=89, ring_method="blocks")
hand = Track("piano", piano, sustain_pedal=[
    (0, 1.), ("4/3", .55), (2, 0.), ("7/3", 1.), (3, 0.),
])
part = place([(0, Note("D3", .25)), (1, Note("A3", .25)),
              (2, Note("F#4", .5))], length=4)
song = Song(hand(part), tempo=[(0, 90), (2, 82)])
```

## Timing

Use strictly increasing **absolute beats** measured from the start of the
score. The schedule belongs to one track. If both hands share one pedal,
put them on that track. A repeated phrase still follows the track's
single schedule. The tempo map applies to notes and all pedal steps.

* 0 closes the dampers, 1 lifts them. Intermediate levels reduce the
  rate of damper contact in proportion to the square of the remaining
  travel. This is an interpolation between measured end conditions.
* A pedal step at key release takes effect before the key opens. A held
  key keeps ringing when the pedal lifts. A later depression catches
  any remaining vibration without restoring lost energy. A repeated
  key that is still down can hold its earlier pedal-sustained resonance.
* Explicit note parameters `pedal=True` and `undamped=True` keep their
  original free-ring behaviour. `undamped=False` overrides the optional
  high-key boundary. The ordinary pedal steps still apply to that key.
* Ringing is finite. The post-key budget is the instrument's release
  bound (normally eight seconds). End the controller sequence with
  zero for an explicit pedal-up in MIDI.

The JSON score keeps rational pedal positions and the original note
gates. MIDI exports CC64 on the track channel, rounded to 0–127, with
unchanged note-offs. External instruments may treat this as an on/off
switch. The built-in MIDI performance reader uses 64 as the switch
threshold while keeping the original controller values.

## Sound

`Piano` and `VoicedPiano` accept `damper_model="felt"` to apply
register-dependent attenuation after contact. A quick reduction is
followed by a quieter residual. The `release` setting scales decay times
relative to 0.18 seconds. `undamped_from` is an optional MIDI boundary
for keys allowed to ring freely. The original source is unchanged
without the new settings. `CoupledPiano` also follows the pedal schedule
using its existing release law and ring-time limit.

`ring_method="blocks"` is optional on the two hammer models. The same
damped unison oscillators are evaluated using block origins and local
phase offsets. Contact integration is unchanged. The floating-point
results can differ slightly from `"direct"`, which remains the default.

The fitted delay and losses are based on isolated staccato hits from
[MAPS, MIDI Aligned Piano Sounds](https://doi.org/10.5281/zenodo.18160555)
by Valentin Emiya, Nancy Bertin and Roland Badeau (CC BY-NC-SA 2.0 FR).
Only numerical parameters enter the renderer. The boundary in the
example is an effective setting for this voice, not an instrument
specification. Half-pedal motion has no measured calibration here.
For unstruck strings, enable the optional
[sympathetic string bank](sympathetic-strings.md). No recorded mechanical
noises are used.

## Checks and examples

`tools/damper_fit.py` and `tools/damper_audit.py` separate calibration and
test keys, compare each note at its own MIDI velocity, and retain the
original timeline. `notes.ears.check_note_onset` checks isolated strikes
with pre-roll for unreliable timing or an early level too close to the
background. It flags them without changing offsets or excluding scores.

Render `examples/paper_lanterns.py` with `NOTES_PEDAL=study` to hear
four matched three-second phrases with no pedal, full pedal, partial lift
and a late catch. The waltz uses `dry` for the older release, `felt`
for key damping alone and `played` for the full pedal performance.
`NOTES_PIANO_PROFILE` may point to a numeric [voicing](piano-voicing.md).
