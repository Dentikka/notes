# Bass contact and travel time

```python
from notes import BassGuitar, Note, Song, Track, cat

bass = BassGuitar.studio(strike_model="travel")
riff = cat(
    Note(30, .75, .77).param(string=4, technique="finger"),
    Note(37, .25, .48).param(string=3, technique="mute"),
    Note(30, .50, .79).param(string=4, technique="thumb"),
    Note(42, .50, .64).param(string=2, technique="pop"),
)
song = Song(Track("bass", bass)(riff), bpm=94, seed=682)
```

[Soft Shoe](../examples/soft_shoe.py) is a 12/8 shuffle. Set `NOTES_SHOE` to
`trio` or `previous` for the whole band, or `solo` or `fixed` for bass alone.
All four share the same score. For the fitted versions, `NOTES_SHOE_PROFILES`
can point to a directory of [calibrated profiles](bass-impact.md) with
instrument ID 1. The main takes use `eq3-profile.json`. The `dual` take
switches to `eq2-profile.json`. The `plain` take always omits calibration.

## Signal path

The first pair of waves covers the distance between the contact and pickup
and the distance via the bridge. Their mean travel time sets the phase
origin for the partials. Each gesture has a short contact delay, release
time, phase scatter and transient tilt. The empirical corrections cover
the first octave of the fretboard. The palm-muted response briefly excites
higher modes, with a shared energy envelope estimated from their gains and
losses. The normal sustain and note-off controls remain active.

The thumb excites a short span near the fingerboard. The impact resonance
therefore follows the open-string frequency, with a smaller fretting correction.
A pulled string travels back before colliding, with the low knock following
the fretted pitch. Both collisions pass through the same slide and bend
readout as the modes. A legato transition bypasses the new launch.
`clank=0.` mutes collisions while preserving the launch.

`strike_model="fixed"` retains the previous Studio signal path and is omitted
from the serialized instrument. Travel is an opt-in Studio control. The
waveguide and Roundwound have their own onset mechanisms.

## Evaluate with separate reference notes

Use the [bass manifest format](bass-impact.md). Run from the repository root.

```sh
python tools/bass_label_audit.py notes.json labels.json
python tools/bass_contact_audit.py notes.json scores.json --profiles profile.json --seed 4433 --workers 3
```

The label check scans each file for distinct attacks after quiet intervals.
It looks for a stable pitch within one semitone of the label using the
fundamental and low harmonics. A pitch hint requires three of five overlapping
windows. These windows are correlated. A strong third partial alone is
insufficient. A hint is a reason to inspect a file. The tool never rewrites
a label or silently moves a note to a different split.

The comparison uses a known string, fret and technique and verifies tuning
near the nominal pitch. Each source gets the measured tuning and the same
random seed. The two Studio variants share a frozen profile. The tool rejects
duplicate files and calibration overlap. Each take is gain matched over
100–300 ms. The main result uses the original pitch-checked onset. A second
result checks a later candidate only after a sustained jump above a weak
precursor. The JSON retains both results and any rejections.

For [IDMT-SMT-Bass](https://zenodo.org/records/7188892) by Jakob Abeßer,
Fraunhofer IDMT (CC BY-NC-ND 4.0), bridge-only profiles used frets 0, 5 and
10 on three instruments. Development used 2, 4, 7 and 9 plus dual-pickup
measurements. The separate bridge-only evaluation used 1, 3, 6, 8, 11 and 12.
It tests new recordings at different frets of known instruments. Four of
360 takes failed pitch validation. No reference waveforms or measured phases
are required to play the scores.

| Mean relative magnitude STFT error, 356 notes | Waveguide | Studio fixed | Studio travel |
|---|---:|---:|---:|
| 0–80 ms | 0.685 | 0.720 | 0.602 |
| 120–500 ms | 0.587 | 0.498 | 0.432 |
| 750–1350 ms | 0.761 | 0.626 | 0.627 |

The error averages three analysis windows of 256, 1024 and 2048 samples.
Travel improved the attack on 302 notes relative to fixed Studio. Absolute
10 ms RMS envelope error fell from 2.70 to 2.12 dB in that window. Timing
of the high-frequency peak did not improve (6.13 to 6.27 ms). These measures
do not establish perceptual equivalence or player-independent realism.
