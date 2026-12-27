# Guitar drive

```python
from notes import ElectricGuitar, PedalDrive

guitar = ElectricGuitar(
    drive_stage=PedalDrive.preset("overdrive"),
    fretting=True, damp_replucks=True, level=.30,
    pickup_position=.06, pickup_width=.04, pickup_q=.7,
)
```

All strings on a track feed the same nonlinear stage. The order is pickup,
optional `pickup_guide`, drive stage, cabinet. Use separate tracks for
independently amplified players. With a pedal selected, the instrument's
`tone` still adjusts the cabinet. Its `drive` control belongs to the original
`GuitarAmp`, selected by `drive_stage=None`. With `amplified=False` the signal
leaves after the pickup and any guide. A standalone `PedalDrive` processes
each channel separately and has no built-in cabinet.

## Voicings

| Preset | Behaviour | Measurement target |
| --- | --- | --- |
| `overdrive` | High bass attenuation before clipping, strong parallel clean path, rolled-off highs | Tube Screamer Mini |
| `crunch` | Broad-band, strongly compressed, with more upper harmonics | Boss BD-2 |
| `distortion` | Hard saturation with asymmetric clipping and a darker output filter | ProCo RAT2 |

Use `PedalDrive.preset("crunch", gain_db=44.)` to change the clipping threshold
relative to the input. The instrument's `level` also affects clipping.
`trim_db` sets the output gain after the filters. `direct` is a linear gain on
the parallel path and can exceed one. `compression` interpolates from asinh
to tanh. `bias` sets the offset before the nonlinear stage.

The presets use 4× oversampling and `integrated=True`. This averages the
waveshaper response across each oversampled cell, assuming linear voltage
between points. A plain `PedalDrive()` uses point samples at 4×. Compare the
two on the same input with the same filters and cabinet.

## Calibration limits

The fits use isolated, paired dry and processed electric guitar notes from
[EGFxSet](https://zenodo.org/records/7044411) by Hegel Pedroza, Gerardo Meza
and Iran R. Roman ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Only scalar parameters enter the renderer. The reference files were
individually normalized and cover one setting of each device. The measured
conditions do not establish absolute voltage gain, a knob mapping, response
to chords or microphone sound.

`tools/pedal_audit.py` fits each model on the six open strings and seventh
fret at the bridge pickup. `tools/pedal_transfer.py` measures the shipped
presets at other positions. Its first comparison drives both models with
the recorded clean pluck. The second uses a procedural string tuned to the
measured fundamental. Both compare line outputs before the cabinet.
The second comparison includes the string and pickup errors.

`examples/signal_fires.py` accepts `NOTES_DRIVE=stock`, `overdrive`,
`crunch` or `distortion`. Set `NOTES_TRIO=1` for the rhythm section.
The stock demo uses drive .65 and tone .5. The benchmark additionally
optimizes the original amplifier's drive, tone and input gain per device.
