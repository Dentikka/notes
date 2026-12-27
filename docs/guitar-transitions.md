# Electric guitar between pick attacks

[Red Dial](../examples/red_dial.py) is an original 25-bar electric trio.
The guitar has 173 notes. The notes, velocity and tempo map remain the
same across all versions. No recorded audio is loaded during synthesis.

## A muted stroke with a short controller trigger

```python
from notes import Fader, Note, PedalDrive, SingleCoilGuitar, Song, Track

source = SingleCoilGuitar.nickel_neck(amplified=False, pick_return=1.)
muted = Note(40, .1, .7).param(string=6, palm_mute=True, palm_span=.185)
a = Note(47, .92, .74).param(string=5)
b = Note(45, 1., .77).param(string=5)
line = muted | a.shift(.5) | b.shift(1.5)
fx = (PedalDrive.rodent(.46, .71), Fader(points=[(0, -4.), (1, 0.), (2.5, -2.)]))
song = Song(Track("lead", source, fx=fx)(line), bpm=116, sample_rate=44100)
```

- `palm_span` gives the physical gate in seconds, between .01 and 3.
  The original duration in beats is retained in the MIDI and IR. The
  model limits extrapolation of the **loss rates** to .04–.80 s. An
  explicit new stroke on the same string, or a `damp_strings` command,
  can still end the sound early. Use the usual `damp_replucks=True`.
  Requires a nickel palm mute with an explicit string. It selects gate
  timing and conflicts with a fret-based override, `palm_close` or
  `mute_decay`. Plain notes keep the established behavior.
- `pick_return` is a 0–1 amount for preparation of the next pluck.
  Both notes need explicit string numbers, 1 for the high string through
  6 for low E. At a transition the outgoing freely vibrating string slows
  before release. A quieter vibration and two filtered contact components
  fill part of the gap. A downward move on one string shifts the residual
  towards the incoming stop. The new pluck stays at its scored onset.
  The mixer skips chords, silent notes, outgoing palm mutes, incoming
  legato, overlapping notes on different strings, gaps over 120 ms and
  attacks less than 38 ms apart. Use separate tracks for polyphonic lines.
- `Fader` follows a piecewise-linear dB curve in absolute beats.
  The endpoint values hold outside its span. Tempo changes, late track
  starts and fractional beats are supported. Insert it after distortion
  to adjust loudness while retaining the same amp response. It works on
  any track. Its points and effects order survive JSON round trips.
- `read_midi_performance(path, capture_bends=True)` in `notes.performance`
  keeps a list of time-stamped channel wheel values in `performance.bends`,
  including resets. Values range from −8192 to 8191. They need a known
  receiver bend range to convert to pitch. The default reader continues
  to reject nonzero bends.

## Measurements from a local reference

`notes.ears.pick_onsets(audio, sr, stamps)` checks the transient near
each approximate MIDI time (seconds). Use clean, sparse pickup signals
with a little lead-in. Each result includes a contrast in dB. `onset`
is absent for weak candidates. This measures a local energy rise and
does not identify the player, note, string or technique.

`notes.ears.palm_stop(audio, sr, pitch=40, string=6)` takes one isolated
stroke starting at its acoustic onset. The sample rate must be 8–192 kHz.
The estimator combines up to four harmonic components, checks for support
of the fundamental and tracks the first persistent 16 dB decline. A
calibration using synthetic nickel strokes converts this time to an
approximate `span` in seconds at default palm pressure. Only apply the
control when `span` is present. A still-ringing note at the end of the
observation can produce `censored=True`. The analysis window is at most
one second. Overlapping instruments, hum and neighboring pitches can
confound the result.

## Reference protocol

[Guitar-TECHS](https://zenodo.org/records/14963133) by Hegel Pedroza,
Wallace Abreu, Ryan M. Corey and Iran R. Roman, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Guitar-TECHS: An Electric Guitar Dataset Covering Techniques, Musical Excerpts, Chords and Scales Using a Diverse Array of Hardware](https://arxiv.org/pdf/2501.03720).

[Muted notes](../tools/palm_span_audit.py) use P2 PalmMute, the fret
split in `coil_palm_audit.py` and the timing controls in
`string_stop_audit.py`. The observation for the new gate is the direct
pickup. The corresponding microphone audio is reserved for evaluation.
A separate comparison runs both DI signals through the same virtual
pedal and cabinet. The DI timing estimate is a reconstruction from a
known recording and pitch. It is not a prediction from MIDI alone.

[Unmuted changes](../tools/pick_return_audit.py) use scale exercises.
The A scale by P2 provides the envelope estimates and a 0–50 ms sweep
of earlier gate releases in 5 ms increments. The 20 ms control minimized
mean envelope error, the 25 ms control minimized timing error. D is for
development, B and G-flat for evaluation, P1 E for transfer. Short
re-triggers, inconsistent string labels, uncertain attacks and long
rests are excluded. The response is measured over the final 106 ms
before each attack, relative to the preceding held section. No recorded
waveforms, phases or noise beds are used in the model.

The comparison uses fixed velocity and nominal pitch. The microphone
comparison uses a synthesized cabinet. Local transitions in these
exercises are about half a second apart. Timing on fast and polyphonic
material requires separate evidence.
