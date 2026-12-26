# Experimental numeric timbre profiles

`SpectralTone` synthesizes up to 32 sinusoidal components and eight independently
generated noise bands. `SpectralProfile` stores at most 16 magnitude knots per
component. Neither stores audio samples, measured initial phases, or an impulse
response. The default profile is a designed sine pluck, not an instrument clone.

```python
from notes import Note, Song, SpectralTone, Track
from notes.ears import spectral_profile

# mono is a known steady reference note, already decoded at sample rate sr.
# Analysis is separate from rendering; only numeric magnitudes are retained.
profile = spectral_profile(mono, sr, expected_hz=220., pitch=57.)
song = Song(Track("profile", SpectralTone(profile=profile))(
    Note("A3", dur=2, vel=.7) | Note("E4", dur=2, vel=.5).shift(2)
), bpm=60)
song.render().write("profile.wav")
```

The analyzer requires at least 0.4 seconds of finite mono audio at 8 kHz or more,
with an audible 0.1–0.3 s anchor. The supplied pitch must be correct. Default
normalization sets that anchor's RMS to 0.02; `normalize_rms=None` retains the
recording's amplitude. Analysis uses tracked spectral peaks, complex demodulation
for magnitudes, and coarse residual noise bands. It does not infer note onset,
velocity, physical material, or a transferable instrument model.

Optional analysis controls retain the original behavior by default:

- `knot_policy="adaptive"` chooses up to 16 magnitude knots using interpolation
  error; `"fixed"` preserves the original grid. Initial attack knots remain.
- `noise_estimator="power_fit"` estimates nonnegative source powers while
  accounting for overlapping analysis/synthesis filters. `"band_rms"` retains
  the original estimate. A stationary synthetic control improves, while real
  attack comparisons remain mixed.
- `cap_noise_energy=True` bounds the sum of independent noise powers at each
  knot by local reference RMS squared. It does not bound every intermediate
  sample or identify physical noise; false preserves the old result.
- `demod_boundary="zero"` adds 0.5 s of zeros at each end for demodulation's
  low-pass filter only. `"legacy"` retains the original boundary treatment.
  The zero-extension assumption is unsuitable for an arbitrary mid-note crop.

Audit onset and choose an audible normalization anchor before comparing attacks.
The probe example accepts explicit per-case `analysis_start`; the onset-audit
example proposes energy-rise candidates that require review. The analysis does
not automatically align a recording. `harmonics=1` is supported and exports one
tone, although internal fundamental measurement uses at least two spectral bands.

Profiles are immutable and validated. `profile.to_dict()` and
`SpectralProfile.from_dict(data)` support plain JSON. The instrument's profile
also round-trips through normal score JSON and the instrument registry. Unknown
profile fields and unsupported schema versions are rejected.

Rendering uses the score's pitch and A4 tuning; `reference_hz`/`pitch` describe
the analysis anchor. Ordinary bends, slides, vibrato and `pitch_points` drive the
oscillators. Components whose maximum frequency reaches 45% of the output sample
rate are omitted; noise bands stay at absolute frequencies and are clipped to
that band limit. Each band has a separate seeded RNG stream, so extending a gate
does not change the note's beginning. The source is mono; the mixer supplies pan.

Envelope knots use seconds from note onset. A two-millisecond gate attack and
`release` (default 0.12 s) control note boundaries. Beyond the profile's final knot,
the envelope fades exponentially with the release time. This prevents an arbitrary
unmeasured sustain; it is not an inferred long-note decay. `level`,
`velocity_reference` (0.7) and `velocity_power` (1.7) control amplitude. Velocity
does not automatically change the spectrum. These controls are not an identified
law for a real instrument.

On a soft E3 guitar take excluded from profile estimation, a fixed soft-note
profile gave dry STFT convergence about 0.17 early and 0.14 at 2–4 seconds after
fundamental-only adaptation. A normal-strength profile did not consistently
transfer to another normal-strength take. Strongly distorted spectra, late tails,
other pitches, dynamics and continuous articulation remain unproven. This source
is an optional reconstruction tool; accepted instrument presets are unchanged.

`lower.interpolate(upper, fraction)` constructs a bounded numeric profile between
two `SpectralProfile` anchors. Ratios interpolate geometrically; by default tone
and noise powers interpolate linearly. Interior fractions use a shared fixed grid of at
most 16 times through the shorter observed endpoint. Zero and one return the
original endpoint objects exactly. Equal component counts, compatible rounded
component numbers and identical noise bands are required. No extrapolation,
velocity inference, automatic source selection or physical register law is
provided. The shared grid may lose temporal detail; compare each anchor on the
same grid before attributing a change to timbre interpolation. A target recording
used to select the fraction is calibration data, not independent validation.

`amplitude_policy="shape_decay"` separates a per-component early RMS anchor
(nine points between 0.1 and 0.3 s) from relative log-amplitude evolution. Missing
anchors fall back to power interpolation. This experimental policy did not give
a consistent improvement on the checked piano transfers; `"power"` remains the
default. Neither policy changes an existing profile or instrument preset.

Diagnostic case manifests may specify `analysis_highpass_hz`, constrained below
one quarter of the known fundamental. Fitting then analyzes that band, and
evaluation/embedding checks apply the same filter to reference and render.
Exported WAV previews remain raw synthesis with a recorded peak-safe gain;
they are not implicitly high-pass filtered. Matched-domain scores must not be
described as a change in the synthesizer. Original references remain untouched.
