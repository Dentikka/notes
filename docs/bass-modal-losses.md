# Optional modal decay control for bass guitar

`BassGuitar.partial_t60_scales` exposes the waveguide's existing positive modal
loss controls. It defaults to an empty tuple, retaining the original bass voice.

```python
from notes import BassGuitar, Note, Song, Track

bass = Track("bass", BassGuitar(partial_t60_scales=(2.8,)))
song = Song(bass(Note("E1", dur=4)), bpm=60)

# A note can override the constructor's factors.
shorter = bass(Note("A1", dur=2, params={"partial_t60_scales": (.7,)}))
```

Factors multiply resolved oscillatory loop-mode amplitude T60s in mode order.
An explicit value above one lengthens that mode; below one shortens it.
Unspecified modes keep their existing losses. Up to 80 finite positive factors
are accepted; zero, negative, boolean and nonfinite entries are rejected. Lists
from score JSON are normalized to immutable tuples. Constructor settings and
per-note overrides use the same validation and DSP path.

The source forms its mathematical excitation before modal correction. No recorded
waveforms or measured phases are used. Pickup filtering, the second polarization,
pitch attack, clank and downstream drive still contribute to the output: changing
one modal lifetime does not guarantee an unchanged attack or a directly measured
acoustic T60. Explicit factors also affect modes in scalar-muted notes.

Factors do not extend the note gate or release allocation. A longer decay needs
a sufficiently long held note to be heard. They are separate from the existing
global `sustain` control and do not identify a real string's material properties.

Nine default/muted/legato voices at 8, 22.05 and 44.1 kHz matched hashes saved
before this extension exactly. Constructor/override equivalence, score JSON and
invalid factors are tested. Initial reference comparisons show tradeoffs: a
fundamental-only factor improves some tails but worsens some early spectra.
This is an optional expressive/calibration tool, not a new accepted bass preset.
