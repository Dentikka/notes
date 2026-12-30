# Bass attack and instrument profiles

`BassGuitar.studio()` is a four-string electric bass. Its two polarization planes
use dispersive oscillators. Each partial has a fast and a slow loss. The pressure
curves depend on harmonic number, string, vibrating length and frequency. The
contact point and two pickup apertures affect the sign and amplitude of the
modes. A separate low impact and several short noise bursts follow the pluck.

For a string-specific adjustment, render the selected `bass_profile`
without `string_voicing`. Pass aligned pairs to
`notes.ears.bass_ring.fit_string_voicing(notes, sr)`. Each item contains
the technique, string (1 = G), fret, reference audio and rendered audio.
Use mono takes of at least 520 ms and at least three frets per combination.
Pass the resulting rows to `BassGuitar.studio(string_voicing=rows, ...)`
with the same base profile. The ten relative harmonic gains in each row
apply before normalization. Unlisted pairs keep their existing sound.

```python
from notes import BassGuitar, Note, Song, Track, cat

line = cat(
    Note(35, .50, .78).param(string=3, technique="thumb"),
    Note(47, .25, .66).param(string=1, technique="pop"),
    Note(35, .25, .43).param(string=3, technique="mute"),
    Note(38, .50, .69).param(string=3, technique="finger"),
    Note(42, .50, .74).param(string=2, technique="pick"),
)
song = Song(Track("bass", BassGuitar.studio())(line), bpm=106, seed=851)
```

String 1 is G and string 4 is low E. Assign a string to stop the preceding note
on a repluck. `legato=True` suppresses impact and pitch kick. Per-note
`clank=0.` leaves the pitched string exposed. A seed fixes the small variations in
pluck position, detuning, phases and collisions. The presets use the same
slide, bend, gate and preamp controls as `BassGuitar.articulated()`. Existing
waveguide scores and `technique="legacy"` retain their source.

`BassGuitar.roundwound()` is a brighter, low-action setup. Increasing velocity
raises the transient and fret buzz more than the ringing level. Its default
touch is a pick. [Whitecaps](../examples/whitecaps.py) uses a bass cabinet
and reduced clank. [After Three](../examples/after_three.py) changes technique
throughout a 25-bar solo. Its default trio works without any external data.

## Calibration from isolated notes

Use separate JSON arrays of labeled notes for fitting and evaluation. Record
one instrument and pickup setting per `bass` ID. Each row has the following form.

```json
{"bass": 1, "string": 3, "fret": 2, "pitch": 35, "mode": "thumb",
 "split": "fit", "member": "take.wav", "path": "takes/take.wav",
 "sha256": "<SHA-256 of the entire WAV>"}
```

Use 44100 Hz WAVs with at least 1.35 s after the detected onset. Paths resolve
from the working directory. Supply three or more distinct positions for each
observed technique. Unobserved techniques retain the unmodified studio response.
Keep evaluation frets separate. The audit rejects exact file reuse across sets.
It reports unsupported pitch and truncated windows explicitly.

```sh
python tools/bass_technique_audit.py fit.json profile.json --fit-studio --retry-onset --seed 919
python tools/bass_technique_audit.py test.json audit.json --compare-studio --profiles profile.json --retry-onset --seed 919
```

```python
import json
from pathlib import Path
from notes import BassGuitar

data = json.loads(Path("profile.json").read_text())
bass = BassGuitar.studio(bass_profile=data["profiles"]["1"])
```

The fitter estimates median errors across positions, twice. Each gesture has
17 bounded dB controls, in the order finger, pick, mute, thumb, pop. Each row
holds ten partial gains, two shelf levels for each of attack and sustain, two
onset levels and one tail level. Only those scalar controls enter the score.
Playback does not read the calibration files.

## Interpreting the audit

The 20 descriptors contain ten harmonic ratios, three short-window levels
and their high-frequency shares above 500 and 2000 Hz, and a late level.
Gain is referenced to 100–300 ms. `delta_db` is synthesized minus recorded.
The classifier knows the fret and string, generates all five candidates with
one seed per position, and selects the smallest mean absolute difference.
It does not transcribe a mixed recording. The same descriptors guide fitting
and scoring. Spectrogram distance provides a separate check.

- Pressure and loss curves were estimated from 280 dual-pickup notes on two
  basses in [IDMT-SMT-Bass](https://zenodo.org/records/7188892) by Jakob Abeßer,
  Fraunhofer IDMT (CC BY-NC-ND 4.0). Another 80 guided development. Generic
  studio was worse on the third bass (4.57 vs 4.30 dB on 259 usable notes).
- With bridge pickup only, calibration used frets 0, 5 and 10 (179 usable).
  Evaluation used 2, 4, 7 and 9 (238 usable). Mean absolute error was
  6.90 dB for articulated, 6.62 dB for studio and 3.63 dB with profiles.
  The corresponding technique counts were 141, 102 and 208 correct.
  Instrument identity was available during fitting. These results concern
  different positions on known instruments.
- A separate 256/1024/2048-point magnitude STFT comparison at measured pitch
  improved from 0.611 to 0.521 in the body and 0.669 to 0.572 in the tail.
  Mean relative error rose from 0.631 to 0.649 in the first 80 ms.
- The velocity response was checked on 112 repeated strikes from the
  [Growlybass](https://github.com/sfzinstruments/karoryfer.growlybass/tree/4f483268fc66b5a6d5781d421c0d11b8d08d3fc6)
  Squier Jazz Bass by Karoryfer (CC0). Seven pitches set the controls and
  seven others were evaluated at four layers and four takes per layer.
  The mapping from layers to velocities (0.35, 0.62, 0.85, 1) is approximate.
  Synthetic repeated strikes still vary less than the recorded ones.

These are isolated-note measurements. They cannot establish perceptual
indistinguishability, accuracy for a different player, or equivalence in a band.
