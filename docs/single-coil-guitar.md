# Single-coil electric guitar

```python
from notes import Note, PedalDrive, SingleCoilGuitar, Song, Track

clean = SingleCoilGuitar(pickup="neck", amplified=False, fret_damping=1.)
lead = SingleCoilGuitar(drive_stage=PedalDrive.preset("overdrive"))
phrase = (Note("B3", 1, .7).param(string=3, pick_position=.12)
          + Note("D4", 2, .8).param(string=3, legato=True, vibrato=.16))
song = Song(Track("lead", lead)(phrase), bpm=92)
```

Set `string=1` for high E or `string=6` for low E. With no string number,
the source selects the highest open string at or below the note for its
geometry. Use explicit string numbers for automatic damping of overlapping
notes on the same string. `damp_replucks=False` disables the damping.

## Signal path

1. A fixed magnet and a pluck position set the modal strengths and signs.
   A distribution of release points rounds the cancellations. The bridge
   pickup is slanted. `pickup` selects `bridge`, `middle` or `neck`.
   Use `pickup_position` or `pick_position` to override the corresponding
   distance from the bridge as a fraction of the open length.
2. Each partial has its own transient and sustained decay. Stiffness depends
   on the string and fretted length. A second vibration plane adds mild
   beating. Bends, slides and vibrato change the phase increments while
   decay continues on the original timeline. `sustain` scales modal lifetimes.
   `fret_damping` ranges from 0 to 1 and changes the decay rate smoothly
   between 0.8 and 1 second. The correction stops growing above fret 14.
3. `pick_hardness` controls the upper partials. `contact` adjusts the brief
   high-order excitation of the winding on strings 4–6. `pick_noise` scales
   a separate short burst of filtered noise. A legato note omits both.
   The standard voicing uses the waveguide for `palm_mute=True` by default.
   [Palm timing and sympathetic strings](plucked-strings.md) covers the
   alternate contact model, the nickel neck pickup and cross-string damping.
4. Pickup filtering and any [pedal](pedal-drive.md) act on the string sum.
   `amplified=False` exposes the direct pickup signal. The default amplified
   path uses GuitarAmp and Cabinet. Instrument `level` changes the amplifier
   input. Track gain acts downstream.

## Controlling the ring of a picked note

```python
from notes import CoilResponse, SingleCoilGuitar

long_ring = SingleCoilGuitar(
    amplified=False, fret_damping=1.,
    response=CoilResponse.preset("fsbs", secondary=1.),
)
upper_ring = SingleCoilGuitar(
    amplified=False, fret_damping=1.,
    response=CoilResponse(secondary=1.75, secondary_corner=1800.),
)
```

`response=None` keeps the original waveform. On ringing notes,
`lifetime` scales both decay times. `register`, `fret`, `touch` and
`treble` vary them with note pitch, vibrating length, velocity and
partial frequency. `colour` and `touch_colour` change the initial
balance of partials. `secondary` sets the lifetime of the weaker
vibration plane relative to the main one. With a positive
`secondary_corner` the fundamental keeps its original lifetime on both
planes. The ratio tends toward `secondary` at high frequencies. This
control has no effect when `polarization=0`. Palm mutes retain the
existing waveguide. A longer decay needs a sufficiently long note gate.

The `fsbs` and `egfx` presets store independently fitted scalar
controls. Their second-plane lifetime ratios are effective fit
parameters. They do not establish how the original strings move.
The `fsbs` version with `secondary=1.` is the sound of
`examples/long_exposure.py`. That choice followed a comparison of
five variants on 60 additional [FreePats FSBS Direct](https://github.com/freepats/electric-guitar-FSBS-direct)
takes (CC0). It gave the smallest mean late-level error there. On
30 different EGFxSet plucks the same settings worsened late levels.
Keep the profile specific to the sound being modelled.

`tools/coil_decay_fit.py` estimates the controls from isolated clean
notes. `tools/coil_tail_audit.py` compares the original sound, global
sustain, an independent fit with shared lifetimes, the two-plane fit
with its lifetime ratio reset to one, and that fit as trained. Besides
full-band metrics it follows narrow peaks across four windows and
rejects lines shared by a majority of calibration recordings. This
diagnostic can miss a moving partial or a note coinciding with a
persistent line.

## Evaluation

Scalar parameters were fitted on 54 clean notes from
[EGFxSet](https://zenodo.org/records/7044411) by Hegel Pedroza, Gerardo Meza
and Iran R. Roman ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
The renderer stores no recorded waveforms, measured phases or impulse
responses. It does not generate continuous electrical hum. Quiet high bands
during the release can fall substantially below the recording background.

`tools/coil_fit.py` fits pluck geometry and relative mode levels.
`tools/coil_audit.py` compares the original waveguide and this instrument
with the same pickup filter and three identical drive stages. Use separate
manifests for fitting, development and testing. The initial evaluation
uses the dry note's estimated frequency, or pass `--nominal` to use only
the score. The extra `--confirm` split measures the optional late loss
against both sources on further unseen frets. The line-level references
come from one instrument, one player, isolated picked notes and individually
normalized audio. They cannot establish general performance on chords,
muted notes, different guitars or miked cabinets.

`examples/night_ferry.py` demonstrates the clean pickup in 6/8.
`examples/signal_fires.py` uses a rock riff and a lead passage.
Select the new instrument with `NOTES_COIL=1`, the older waveguide with
`NOTES_COIL=0`, and the optional late correction with `NOTES_FRET_DAMPING=1`.
