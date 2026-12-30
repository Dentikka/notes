# Solo violin and string choice

For sustained upper lines, `Violin.chamber()` uses the concert body with
restrained finger vibrato, moving overtone levels and a slower pressure
rise. Slur connected notes to keep one attack per stroke. Use
`Violin.chamber(pressure_rise=0.)` for a quicker entrance or override
`vibrato` in semitones. The preset serializes as ordinary concert settings.

### String-specific calibration

For upper-register friction, `notes.ears.fit_violin_air(notes, sr)`
looks for a common 220–360 Hz resonance below the played notes. Use
at least four different MIDI keys from 74 to 105, each supplied as
`(key, velocity, mono_sustain)` with at least half a second of sound.
Use one instrument and microphone. Pass the result to
`Violin.chamber(air_mode=result)`. An empty result preserves the original
response. The two calibrated levels assume `bow_noise=.016`. Inspect
the recording for interference first, since a persistent narrow noise
source can resemble a body resonance.
Provide the matching synthesized sustains as `previews` to fit only
the missing band power and leave an already adequate balance intact.

`notes.ears.fit_violin_entry(notes, sr)` accepts (MIDI key, velocity,
recorded sustain, synthesized sustain) pairs including the attack and
750 ms after onset. Use four or more different pitches at each velocity.
Pass the result to `Violin.chamber(entry_profile=rows)` with the same
air mode as the preview. Each row gives velocity, four pressure offsets
and four additional low friction offsets in dB. The anchors are 20, 60,
115 and 200 ms at nominal attack. The gesture fades out by 500 ms and
does not restart at a legato transition. It fades in from MIDI 69 to 74.

To adjust waveform asymmetry, `notes.ears.fit_bow_phase(notes, sr)`
compares peak levels and absolute skewness across at least four pitches.
Supply (MIDI key, recording, preview) triples with 500 ms of mono audio
aligned to each attack. Pass the result to `body_phase` on violin or cello.
The optional all-pass section changes phase while preserving its magnitude
response. Check a different set of pitches before adopting a profile.

Use mono sustains at a common sample rate, with explicit fingering. Each
item contains a string name, MIDI key, velocity in (0, 1] and a mono array.

```python
from dataclasses import replace
from notes import Violin
from notes.ears import fit_violin_strings

voice = Violin.chamber()
rows = fit_violin_strings(voice, [("A", 76, .65, stopped_e5),
                                  ("E", 76, .65, open_e5)], sr)
voice = replace(voice, string_responses=rows)
```

Only harmonic level corrections in dB enter the score. Repeated takes
are pooled within each string, key and velocity. Calibrate with the same
instrument settings that will render the part. On string changes the
engine interpolates the corrections in dB over the written transition.
Unlisted strings and unmeasured written pitches use the global
`bow_response`. Vibrato cannot select a missing stop. A per-note
`bow_response` overrides both.

`Violin.concert()` adds a new procedural voice alongside the original
`Violin()`. The example moves the same A4 from the G string to the D
and A strings. The notes share one continuous bow, with a reversal at
the last note. The MIDI pitches stay the same.

```python
from notes import Note, Song, Track, Violin, cat

a = Note(69, 1, .65)
part = cat(
    a.param(violin_string="G"),
    a.param(violin_string="D"),
    a.param(violin_string="A").rebow(),
).slur(transition=.038)

solo = Violin.concert(violin_color=.4, vibrato=.11, bow_grain=.75)
song = Song(Track("violin", solo)(part), bpm=72, sample_rate=44100)
```

## Playing controls

- Set `violin_string` on a note or instrument. The default `"auto"`
  selects the highest open string at or below the written note. The
  selected string stays fixed through vibrato. An unspecified note
  inherits the instrument setting, including inside a slur.
- The calibrated span for each explicit choice is G3–C5, D4–G5,
  A4–D6 or E5–A7 respectively. Automatic selection extrapolates outside
  the overall range. Only the two chosen strings participate in a
  crossing, even if they are separated by another open string.
- `violin_color` on the instrument blends two body and friction
  profiles. 0 emphasizes individual resonances and 1 has a more
  even register and brighter sustained sound. The blend operates on
  control signals in dB. It does not crossfade recordings.
- `bow_grain` scales pitch drift and variations in overtone strength from
  0 to 1. `bow_noise` still controls the amount of friction noise.
  Both can be set per stroke. Use `bow_grain=0., vibrato=0., bow_noise=0.`
  to inspect the harmonic component with fixed pitch.
- The four velocity anchors are .35, .50, .65 and .90. A quiet
  sustained note builds more slowly and has a later high-frequency
  attack. `attack` scales that rise relative to .12. `release` bounds
  the tail. Short gates compress both movements.
- For legato passages, use `slur()`, `rebow()` and `bow_dynamics()`.
  The musical clock drives the transition knots. The resulting pitch
  and bow paths share a continuous phase. Independent all-pass sections
  disperse the partials before adding synthesized friction noise.

## Listening and reproducibility

[The mazurka Copper Maple](../examples/copper_maple.py) uses 103 violin notes
over 32 bars. The `NOTES_MAPLE` environment variable selects a take.

| Take | Content |
|---|---|
| `duet` | Concert violin and balanced grand piano with room returns |
| `solo` | Dry violin, written fingerings, first body profile |
| `bright` | Same dry performance, second profile |
| `auto` | Same performance, automatic string choice |
| `classic` | Original dry violin, same timing and expression |
| `stops`, `old_stops` | Eight strokes on three pitches, concert and original voices |

The [audit](../tools/violin_audit.py) measures 1.25 seconds of each
sustained note and independently checks the attack and release.
The instrument stores numerical gains, with no samples, microphone
impulses or recorded phases. The fitted gains describe a combination of
player, instrument, microphone and room.

- [TU-Note Violin Sample Library](https://doi.org/10.14279/depositonce-6747),
  Henrik von Coler, Jonas Margraf and Paul Schuladen, CC BY-ND 4.0.
  SingleSounds DPA, 184 calibration, 52 development and 100 test notes
  with disjoint pitch sets. The original model with separate calibrated
  `bow_response` tables per string and optimized ADSR per dynamic had
  4.29 dB mean error across the first six harmonics. The first concert
  profile reached 3.11 dB. Automatic fingering reached 3.58 dB.
- [Good-sounds](https://zenodo.org/records/4588740), Oriol Romani Picas,
  Hector Parra Rodriguez, Dara Dabiri and Xavier Serra, CC BY 4.0.
  The first profile transferred poorly to pack 19. After examining this
  failure, 31 notes on even MIDI keys were used to fit the second profile.
  On the 37 odd-key notes, the same error was 6.40 and 4.96 dB respectively.
  This was a follow-up within an already examined collection.
- [University of Iowa violin](https://theremin.music.uiowa.edu/misviolin.html).
  On 100 other notes, using their median pitch for all versions, the
  original and bright voices scored 5.88 and 5.83 dB respectively.
  The mean error across 25 frequency bands fell from 6.69 to 4.93 dB.
  Agreement in broad bands does not guarantee a match to each overtone.
