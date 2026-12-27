# Sympathetic piano strings

```python
from notes import Note, Piano, Song, Track

piano = Piano(model="hammer_damped", ring_method="blocks",
              damper_model="felt", undamped_from=89,
              sympathetic=.5, resonance_diffusion=1.)
hand = Track("piano", piano, sustain_pedal=[(0, 1.), (1, 0.)])
# Hold the upper A silently while striking the lower A.
part = Note("A4", 3., 0.) | Note("A3", .25, .75).shift(.1)
song = Song(hand(part), bpm=60)
```

The strings share a bridge within a single track. Put both hands on the
same track for interactions. `Piano`, `VoicedPiano` and `CoupledPiano`
all accept the following controls.

| Parameter | Default | Effect |
| --- | --- | --- |
| `sympathetic` | 0 | Gain of the additional response from 0 to 2. Zero bypasses the bank. |
| `resonance_time` | 1 | Multiplier of free-string lifetimes, 0.25 to 2. |
| `resonance_diffusion` | 0 | Amount of the diffuse impact response with the pedal down, 0 to 1. |
| `resonance_only` | False | Isolate the additional signal for inspection before effects. Requires a positive gain. |

A zero-velocity note on a track with the bank enabled opens a key without
a hammer strike. JSON retains that gesture. MIDI 1.0 uses zero velocity
for note-off, so the exporter omits silent gestures instead of inventing
audible notes. Normal notes and [pedal CC64](piano-pedal.md) are preserved.

## Mechanism

Each of the 88 keys receives the other keys' generated bridge signals
and short, procedurally excited transients. The bank excludes each key's
own drive. Up to six inharmonic modes per key follow concert pitch and
the instrument's stiffness. Held keys take priority over the pedal.
Permanently undamped high keys use `undamped_from` when configured.
Damping changes the modal state at each movement without resetting
phase. An optional short diffuse response represents unresolved energy
and decays faster as the pedal rises. It cannot restart on re-pedalling.

This is a one-way approximation. It does not feed energy back into the
original hammer and string integration or identify a real piano's full
coupling matrix. The preview gain for `resonance_only` can require a
track boost to clear the absolute loudness gate. Keep normal mixes at
their original track gain.

## Auditions and checks

Set `NOTES_STRINGS` when rendering `examples/north_window.py`.
`plain` bypasses the bank, `open` uses gain 0.25 and no diffuse component,
and `body` uses gain 0.5 with diffusion 1. `return` isolates the response
of `body` with extra gain for listening. `keys` repeats an A2 attack
with four different silent-key configurations, without pedal.

`notes.ears.keyboard_energy` measures spill near other piano keys and
at comparison bands shifted by 50 cents on either side. It excludes
frequencies near the struck key's nominal harmonics. Use a single held
note starting at its aligned onset. The test is sensitive to tuning,
inharmonicity, room colour and background noise.

`tools/sympathetic_audit.py` compares the original sound with the modal
response, an equal-energy algorithmic room and deliberately shifted
receivers. Calibration and evaluation use separate pitches from
[MAPS, MIDI Aligned Piano Sounds](https://doi.org/10.5281/zenodo.18160555)
by Valentin Emiya, Nancy Bertin and Roland Badeau (CC BY-NC-SA 2.0 FR).
Only individual held notes were used. Note pairs differ in MIDI velocity
and in how long the key stays down. Measurements end before either key
is released. All render inputs are numerical controls and synthesized
signals. No recorded audio or measured phases are used as carriers.
