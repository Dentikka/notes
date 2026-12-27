# Studio kick and toms

The `studio` setting in `RockKit` changes the bass drum and four toms.
The snare, cymbals and hi-hat keep their own settings. The default shell
model remains `legacy`.

```python
from notes import RockKit, Song, Track, hit, place

kit = RockKit(shell_model="studio", shell_overheads=.57, shell_ambience=.23)
part = place([
    (0, hit("kick")),
    (.5, hit("tom_hi").param(hit_position=.23)),
    (1, hit("tom_mid").param(decay=.82)),
    (1.5, hit("tom_lo").param(tune=-1.)),
    (2, hit("tom_floor")),
])
song = Song(Track("kit", kit)(part), bpm=100, sample_rate=44100)
```

| Sound | MIDI | Main pitch at rest |
|---|---:|---:|
| kick | 36 | Several low modes |
| tom_hi | 50 | 112.5 Hz |
| tom_mid | 47 | 85.0 Hz |
| tom_lo | 45 | 80.9 Hz |
| tom_floor | 41 | 61.3 Hz |

Use the per-note `shell_model` to change the source for one hit.
`hit_position` runs from the centre at 0 to the edge at 1 on studio
shells. It changes the balance between the lowest and higher modes on
toms and the contact sound on the kick. `click`, `kick_body` and
`kick_damping` control the beater, secondary vibration and losses.

Velocity affects the pitch drop, colour and energy. The toms have fast
and slow pitch relaxation. `tom_glide` and `tom_glide_time` scale their
extent and time constants relative to the defaults .22 and .08.
`tom_velocity_glide=0` holds the pitch trajectory at the hard-hit setting.
`decay` changes amplitude damping independently. The studio model uses a
small set of shell resonances plus higher modes. Each `tom_modes` step
above 7 adds one high mode. `tom_damping` changes upper losses.

The direct `voice()` signal represents the close microphone. On a track,
`shell_overheads` and `shell_ambience` add two synthetic stereo microphone
pairs, each with a linear gain from 0 to 1. Both default to zero. These
sends receive only the kick and toms, after hit dynamics and before track
effects. The close signal stays in place. The pairs use generated delays,
frequency shaping and reflections. No recorded sound or impulse response
is used at playback.

## Comparisons

Set `NOTES_PASS` for [Ember Pass](../examples/ember_pass.py) to `band`,
`room`, `close` or `previous`. All four have the same drum score.
The previous model plays the new floor tom with its legacy membrane
algorithm. For [Ten strikes](../examples/drum_stairs.py), set
`NOTES_STRIKES` to `studio` or `legacy`.

[Shell audit](../tools/shell_audit.py) and [mic audit](../tools/shell_mic_audit.py)
use the six instrument XML files and individual 16-channel WAVs from
[MuldjordKit 3](https://www.drumgizmo.org/wiki/doku.php?id=kits:muldjordkit)
by Lars Muldjord, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Drum samples provided by DrumGizmo.org. The audits map each hit's rank
within its instrument to a velocity from .2 to 1. This is a proxy for
strike strength. All channels of a strike stay together. The second kick
is an instrument transfer check within one recording setup.
