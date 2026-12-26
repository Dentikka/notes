# Conditional bass decay calibration

`examples/spectral_decay_audit.py` measures H1-H8 local decays from frozen source
WAVs and known-note reference recordings. The manifest has the same structure as
`spectral_transfer.py`. Source filenames are `case-00.wav`, `case-01.wav`, etc.
Reference hashes are checked; both inputs use the manifest's analysis highpass.
Windows `.2-.8`, `1.2-1.8` and `2-3` seconds refer to the original clip clock.
Missing windows are null; rejected slopes remain visible without a T60.

The optional `--propose-from LABEL` writes `proposal.json`. LABEL must identify
the bass baseline that produced the supplied source WAVs. The caller must retain
that provenance; the tool cannot infer an instrument specification from a WAV.
It starts from unchanged modal losses and proposes independent factors for H1-H5.
Both measured decays must be reliable, with at least 95% fundamental support.
The slope ratio initializes the modal T60 factor, bounded to `.25-8`; rejected
components retain one. The existing reliability guards require 40 dB audibility,
residual at most 1 dB, explained variance at least .8 and at least .25 dB decline.

```text
python examples/spectral_decay_audit.py cases.json frozen-source/ audit/ --propose-from pickup17
python examples/spectral_transfer.py audit/proposal.json corrected-source/
```

The output contains numerical controls. It carries no waveform or measured
phase. Observed slopes include polarization, excitation, readout, pitch motion
and nonlinear inserts, so they do not identify physical modal losses. Re-render
the proposal, test later windows and other recordings before accepting it.
`spectral_transfer.py` accepts a nonnegative integer `seed` per case (default
271) and records it in the measurements for checks with a different realization.

On 13 known notes, early calibration reduced the mean absolute slope discrepancy
of 50 eligible components from 5.61 to .57 dB/s. Relative to the unchanged `.17`
readout baseline, early spectral convergence improved 13/13 and MERT 9/13;
late same-note predictions improved 10/10 and 8/10. A frozen second seed retained
those counts. These early measurements overlap the calibration window.

Four additional picked-note recordings received the frozen finger-note factors
at their corresponding pitches, without refitting. Early convergence improved
4/4 and MERT 3/4; three available late windows improved 3/3 and 2/3. Transfer
therefore remains mixed, especially for attack and timbre. No common bass preset
is replaced, and this result does not establish full instrument realism.

## Matched drive control

`spectral_transfer.py` optionally accepts `drive_control: "small_signal"` in a
case. The default `"original"` retains the ordinary source and insert chain.
Only `Drive` is replaced by its derivative at zero: gain, actual oversampling
resamplers, final lowpass and wet/dry mix remain. Other inserts are unchanged.
This diagnostic differs from setting bass drive to zero, which removes the
insert's filtering and gain as well. Measurements record the selected control.

On two prior regressions and two improved controls, eight original WAVs matched
the frozen earlier renders exactly. Four numerical tests compare the diagnostic
with the actual Drive derivative and verify the original/other-insert paths.
Late B1/F#1 MERT regressions persisted under this linearization, while the two
improved controls retained their advantage. This intervention does not support
nonlinear drive as the main explanation of those late regressions.
