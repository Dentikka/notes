# Snare contact and drum gestures

`RockKit.acoustic()` selects a studio kick and toms, a two-head snare,
plate hi-hats and bronze cymbals. `RockKit()` retains the previous defaults.
Select `RockKit(snare_model="club", rimshot=0.)` to change just the snare.
Overhead and room returns are opt-in.

```python
from fractions import Fraction
from notes import RockKit, Song, Track, hit, place, snare_buzz, snare_flam, snare_roll

kit = RockKit.acoustic(snare_model="club", shell_overheads=.49, shell_ambience=.23)
gap = Fraction(1, 16)
bar = place([
    (0, hit("snare", .25, .78).param(hit_position=.16)),
    (.5, hit("snare", .25, .6).param(snare_mute=.5)),
    (1-gap, snare_flam(gap=gap, vel=.82).param(rimshot=.42)),
    (1.5, snare_buzz(vel=.67)),
    (2, snare_roll(1.75, hits=24, vel=.28, end_vel=.75, seed=64)),
    (3.75, hit("snare", .18, .77).param(wires=0., snare_mute=1.)),
], length=4)
song = Song(Track("kit", kit)(bar), bpm=110, seed=72, sample_rate=44100, loudness=-24.)
```

## Playing the drum

- `hit_position` runs from the centre (0) towards the outer head (1).
- `snare_mute` is palm pressure from 0 to 1. In the club model a partial
  touch has its own velocity-dependent excitation. The palm also damps
  earlier strokes on this track. Subsequent free strokes overlap naturally.
- `wires` goes from disengaged (0) to full contact (.8). Higher values up
  to 1 add brightness. `rimshot` controls the rim accent from 0 to 1.
- `snare_flam` begins with the grace note. Place it one gap before the beat
  of the main stroke. `snare_buzz` shortens successive gaps. `snare_roll`
  has seeded fluctuations in spacing and force. Use `feel=0` for even spacing
  and a linear velocity ramp. Lengths are in quarter-note beats.
- The score and MIDI contain a note per contact. MIDI quantizes to ticks,
  with velocity rounded to seven bits. The JSON score retains the additional
  technique controls and the instrument configuration.

[Ghost Train](../examples/ghost_train.py) includes a four-bar solo at beat 56.
Set `NOTES_GHOST` to `band`, `kit`, `snare`, `close`, `old`, `studio`,
`bare` or `muted`. The two other scores use different ensembles and metres.
[Night Shift](../examples/night_shift.py) uses a studio snare in 5/4.
[Glass Kite](../examples/glass_kite.py) pairs a concert steel guitar with
violin and cello in 3/4.

## Crossings mixer

Render the three scores above with `notes render`, using output names and
subdirectories `band/band`, `kite/kite` and `shift/shift` under one directory.
Choose 24-bit WAV. Use `python tools/field_notes.py DIRECTORY --set crossings --workers 3`
to embed all ten aligned tracks in a single offline HTML mixer. Each
part includes its own effects. The builder checks the summed stems
against the master and verifies the lossless FLAC conversion.

## Measurement protocol

Synthetic damped modes and shaped random excitation produce every stroke.
The noise envelope includes delayed contact around 22 ms. Mode energies
were fitted to median band powers, resonance peaks and time windows with
iteratively reweighted nonnegative least squares. The engine needs no
recordings, recorded phases or impulse responses.

- Studio pair from [MuldjordKit 3](https://www.drumgizmo.org/wiki/doku.php?id=kits:muldjordkit)
  by Lars Muldjord, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Drum samples provided by DrumGizmo.org. For analysis the top signal was
  combined with the polarity-reversed bottom signal at 0.45 gain. All
  microphones of each strike stay together. The 56 hits were split into
  28 for fitting, 9 for development and 19 for evaluation.
- Club close mic from [Virtuosity Drums](https://versilian-studios.com/virtuosity-drums/),
  Versilian Studios and Karoryfer Lecolds, performed by Austin McMahon, CC0.
  [Library revision](https://github.com/sfzinstruments/virtuosity_drums/tree/9f04cf9a734527edfbb0a4eee1f674e45bbf71bc).
  The [manual](https://versilian-studios.com/wp-content/uploads/2026/04/VirtuosityDrumsManual.pdf)
  specifies partial hand muting. Odd layers supplied the fitted profiles.
  The first evaluation used 82 even single hits. The partial-touch model
  was added after inspecting that evaluation. Its 14 repeat comparisons
  are diagnostic and need a fresh confirmation set.

[Single-hit audit](../tools/snare_contact_audit.py) takes a folder and an
output JSON path. Supply `protocol.json` with studio records containing
`id`, `v`, `path`, `sha256`, `role` (fit, dev, test) and `seen` (boolean).
Provide `virt.json` with club records containing `id`, `v`, `name`, `sha256`,
`art` and `wires` (boolean). Place the club files under `virt/`. Studio paths
are resolved from the working directory. Install the media extra for FLAC.
The velocity proxies are studio power rank and club SFZ layer midpoint.
The audit checks file hashes and averages three seeds within each recording.
It compares the previous resonant preset and the new drum at equal input
velocity. Spectral error is the mean absolute deviation across 16 bands
and 11 time windows relative to the first 25 ms RMS, floored at -65 dB.
Overall strike levels are compared separately using a single fitted
offset per model and kit.

[Gesture audit](../tools/snare_roll_audit.py) uses the same folder and a
separate output path. It evaluates four continuous rolls, twelve flams
and twelve buzzes. The roll rate is fixed at 25 strokes per second.
The gated control fades out each stroke in the last 6 ms before the next
one, retaining the exact same contact waveforms. The grid control removes
the timing and force fluctuations. Roll intensity is a controller proxy.

Two kits cannot establish general realism. In particular, off-centre
decay with wires engaged, the duration of rim accents and rebound
timing still vary substantially. The club model does not measure a
separate rim response with disengaged wires. Studio palm pressure and
off-centre response are approximations.
