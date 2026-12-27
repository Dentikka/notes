# Piano key release and returning action

```python
from notes import Note, Piano, Song, Track, place

voice = Piano.grand(register_model="balanced", damper_model="graded", key_return=1.)
part = place([(0, Note(57, .2, .65)), (.5, Note(57, .15, .55)),
              (1, Note(74, .6, .7).param(key_return=.5))], length=3)
song = Song(Track("piano", voice, sustain_pedal=[(1, 1.), (2, 0.)])(part), bpm=90)
```

On hammer pianos, `graded` applies two curves to the vibrating strings after key-up.
The fundamental and upper modes have separate losses. Both follow cumulative
contact with the felt, including half lift and re-pedalling. The independent
soundboard transient decays on its own. The `release` setting scales both
decay times relative to 0.18 seconds. The standard grand still uses `felt`.

The optional `key_return` gain runs from 0 to 3, with 0 as the default. It
scales a short burst of damped frame modes following the physical key release.
It follows the key even when CC64 keeps the strings free or when the key is
above the damper boundary. A silent note adds no noise. Set it per instrument
or per note. The model uses strike velocity as a weak proxy for action speed.
Neither a sound file nor an impulse response is needed.

An experimental `repeat_lift=True` lets later presses on the same key lift
the damper on earlier, decaying notes even with no pedal. This freezes the
accumulated damping. The new strike still starts from a separate hammer state.
Keep it off for the example takes. The separate [restrike controls](piano-restrike.md)
model hammer feedback and quick damper preparation.

## Listening

Render [Copper Tickets](../examples/copper_tickets.py) with the CLI.
Set `NOTES_TICKETS` to choose a take. The four dry variants have matching
note events, tempo and per-note controls.

| Take | Sound |
|---|---|
| stage | Graded grand with key return, phrase dynamics and room |
| dry | Graded grand with key return |
| strings | Same dry performance with key return muted |
| previous | Same pedal and notes using felt and no key return |
| no_pedal | Same dry performance without CC64 |
| study, old_study | Four short and long pairs followed by repeated D4, new and previous sound |

The three-piece [Field Notes](../tools/field_notes.py) mixer accepts
`--set tickets --bits 24` and a parent folder containing CLI masters
`moss/moss.wav`, `stage/stage.wav`, `exit/exit.wav` and their matching score,
metadata and MIDI files. Render [Moss and Snow](../examples/moss_and_snow.py),
the stage take and [Fifth Exit](../examples/fifth_exit.py) respectively.
The HTML has independent solo, mute and gain controls. Only unprocessed
master sums with no limiter reduction can be reconstructed from their stems.

## Measurement

[MAPS, MIDI Aligned Piano Sounds](https://doi.org/10.5281/zenodo.18160555)
by Valentin Emiya, Nancy Bertin and Roland Badeau (CC BY-NC-SA 2.0 FR)
provides close and ambient Disklavier exercises. Use only the isolated ST,
NO and RE files. [Salamander Grand Piano V3](https://github.com/sfzinstruments/SalamanderGrandPiano/tree/3382bf9496bba2486f5ab0de55a264d1dfc38404)
by Alexander Holm ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/))
provides individual key releases for the spectrum and timing of the action.
The renderer contains analytical oscillators and numerical controls only.

```shell
python tools/key_lift_audit.py REF --split test --out held.json
```

Place the WAV/MIDI pairs under `REF/ENSTDkCl/ISOL/{ST,NO,RE}` and
`REF/ENSTDkAm/ISOL/{ST,RE}`. The script also accepts the same directories
without the ISOL level. A local `index.json` in a group enables SHA-256 checks.
Use `--groups Cl-ST Cl-NO` to measure the close single strikes alone.

Keys are partitioned by MIDI number modulo five. Residues 0 and 2 fit the
new parameters, 3 checks the design, 1 and 4 measure the result. This split
applies to the release work only. Earlier piano components used other splits.
Both microphone sets use the same instrument.

For damped keys, compare relative energy in a fundamental and an overtone band
on the MIDI clock. ST uses the attack as an anchor. NO uses the last sounding
portion before the damper returns. The measured noise floor limits the useful
range. Bands with less than 15 dB of headroom or an anchor below −82 dBFS
are omitted. Average within band, strike, then key. The report lists each
key, its residual error and its change from felt. Intervals resample whole
keys together across models. A positive change means lower error.

The two model lists in the JSON differ. For single notes the alternatives are
felt, 16% longer felt, graded and graded with key return. For the 15-strike
RE sequences they are felt, graded, graded with repeated lift, and repeated
lift with key return. Strike level is relative to the first strike. Gap
contrast compares each attack to the previous short gap and caps positive
contrast at 45 dB. The RE check includes quiet and missed attacks. The
undamped NO check compares the low mechanical peak with the initial strike.
These observations do not measure perceived realism.
