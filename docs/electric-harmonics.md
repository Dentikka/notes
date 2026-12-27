# Electric guitar harmonics

[Blue Hour](../examples/blue_hour.py) uses a low input level for a lightly
driven guitar. Its two direct pickup profiles and three pedal settings are
also available independently.

```python
from notes import Cabinet, Note, PedalDrive, SingleCoilGuitar, Song, Track

guitar = SingleCoilGuitar.wide_pick(amplified=False)
pedal = PedalDrive.rodent(mode="solo", input_db=-23.)
fx = (pedal, Cabinet(model="combo", room=0.))
a = Note(59, .87, .70).param(string=3, pick_hardness=.58)
b = Note(62, 1.5, .76).param(string=3, vibrato=.08, vibrato_delay=.28)
song = Song(Track("lead", guitar, fx=fx)(a | b.shift(1)), bpm=80, sample_rate=44100)
```

## Source

- `SingleCoilGuitar.round_pick()` models the moving zeros caused by a
  finite-width release and a stationary sensing region. The width
  reduces the depth of the notches. Frequency, string and fret control
  the decay of each mode.
- `SingleCoilGuitar.wide_pick()` models two sensing regions. Opposite
  phases at these locations partially cancel a mode. The response has
  a different polarity, string stiffness and decay law.
- These are effective profiles. The original XML lists the physical
  pickup settings as unknown. The names describe the simulation.
- `harmonic_motion` from 0 to 1 adjusts relative phase at release,
  tension relaxation and dispersion of the low harmonics. The
  fundamental receives no differential correction. The optional
  per-note `stiffness` overrides the fitted stiffness.
- Give the string as a number from 1 (high E) through 6 (low E).
  The fit spans open through fret 20. Both presets accept
  `pick_position`, `pick_hardness`, `contact`, bends, vibrato,
  `pick_return` and `sympathetic`. The fitted response applies to
  ringing notes. Palm-muted notes use the separate contact model.
- With `amplified=False`, the shared pickup filter remains in the
  instrument inserts. Set the track effects to add an external
  pedal and speaker. With amplification enabled, the two presets
  include the normal pedal with a 23 dB input pad and the combo
  speaker. Older guitar presets keep their earlier behavior.

## Distortion and gain

`PedalDrive.rodent()` accepts `mode="normal"`, `"turbo"` and `"solo"`.
The two additional positions use the measured settings with distortion
and filter both at .5. The normal mode retains continuous controls.
`input_db` acts on the entire input before the dry and clipped paths
split. The default on a standalone pedal is 0 dB. `trim_db` adjusts the
output. Use track gain or a fader to compare settings at equal loudness.

`notes.ears.drive_response(dry, wet, sr, frequency)` takes aligned mono
arrays and a nominal fundamental in Hz. Pass one isolated pluck, starting
at the attack. The three default windows span .04–.14, .17–.27 and
.30–.40 seconds. The pitch search uses only the input. Levels are
relative to power in each window. The result gives gain, the change in
relative level of the first six harmonics and the change in the 2.5–6 kHz
band. It measures the paired signals without assigning a cause to the
difference. Chords, large bends and unmatched timing can give invalid
interpretations.

## Listening and audit

`NOTES_BLUE` selects `band`, `wide`, `round`, `middle`, `clean`, `solo`,
`turbo` or `hot`. The seven isolated takes use the same MIDI and speaker.
The older middle pickup has a single level correction fitted on training
notes. The hot take removes the 23 dB pad. The quartet adds piano, bass,
drums and room effects. No recording is loaded when rendering any take.

[Audit code](../tools/round_pick_audit.py) uses local files. The first
profile was fit to even frets in the first chromatic pass. Four odd frets
were used for development and six for evaluation. The second pass was
first examined as a transfer test, then used to fit the wide profile on
even frets. The comparison on the remaining odd frets is a follow-up.
A separate dry test uses the third instrument. No recorded waveforms,
phases or impulses are part of the synthesizer.

- [ToneTwist AFx dry input](https://zenodo.org/records/10455730) and
  [Rodent reamping](https://zenodo.org/records/10796378), Marco Comunità,
  CC BY-NC 4.0. Only isolated notes from IDMT-GTR2 were analyzed.
- [IDMT-SMT-GUITAR](https://zenodo.org/records/7544110), Fraunhofer IDMT,
  CC BY-NC-ND 4.0. Only fret 0–20 exercises and their labels were used.
  The source files identify the two passes as Fender Stratocaster and
  Gibson Les Paul. The dry transfer check uses Aristides 010.

The pedal audit includes both an actual dry input as a control and
synthesis from nominal pitches. The comparison after the cabinet applies
the same software cabinet to the recorded and synthesized pedal outputs.
There is no paired physical speaker recording in this test. The band
energy and modulation errors are separate metrics. A smaller spectral
error alone does not establish that the guitar sounds more natural.
