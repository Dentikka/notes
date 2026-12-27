# Bass pickup readout position

## Articulated bass

Use `BassGuitar.articulated()` for a four-string direct signal with two sensing
points. The preset enables fret tracking and stops the previous note on the
same explicitly assigned string. The other strings continue ringing.

```python
from notes import BassGuitar, Note, Song, Track, cat

bass = Track("bass", BassGuitar.articulated())
phrase = cat(
    Note(33, .75, .8).param(string=3, technique="finger"),
    Note(33, .75, .8).param(string=3, technique="pick"),
    Note(33, .5, .6).param(string=3, technique="mute"),
    Note(33, .5, .8).param(string=4, technique="thumb"),
    Note(45, .5, .7).param(string=2, technique="pop", clank=.23),
    Note(43, 1., .6).param(string=2, technique="finger", legato=True),
)
song = Song(bass(phrase), bpm=106, seed=271)
```

Strings 1 through 4 are G, D, A and E. An assigned note must lie within
frets 0–24. The source infers the lowest available fret without an explicit
string, but only explicit assignments trigger damping on repeated plucks.
The preset's `pickup_position` is the sensing midpoint relative to open
length. The sensing apertures and their separation scale with the fret.
Constructor `pick_position` is a nominal distance modified by the gesture.
A note's `pick_position` overrides that gesture distance directly, measured
from the bridge in open-string lengths. It must lie on the vibrating part.

The `mute` gesture and `palm_mute=True` use the same faster modal losses.
`thumb` represents a downward slap and `pop` a pulled string striking
the frets. The timing of the rebound depends on the note's period.
Per-note `clank` ranges from 0 to 2. `legato=True` omits fret impacts and
the pitch kick. These gestures are procedural approximations. The JSON
score stores the technique and string choices. MIDI carries the notes and
velocities. See [Turnaround](../examples/turnaround.py) for a longer example.

## Legacy bass

`BassGuitar(pickup_position=.17)` changes the effective sensing point as a fraction
of this note's vibrating string length from the bridge. The default `.2` retains
the original integer-delay comb readout and its fundamental normalization.
The constructor and per-note `pickup_position` accept finite values from `.01`
through `.5`; booleans are rejected. Score JSON retains both settings.

This changes harmonic balance after the string has been excited. It does not
change the excitation RNG, modal losses, or actual contact position. The readout
is a simplified comb with an integer-sample lag; it does not model a pickup's
finite aperture, magnetic response, or physical position across frets. Positions
are explicitly relative to each note's vibrating length, with no automatic
string or fret inference.

At `.2`, this readout suppresses the fifth harmonic of an ideal periodic string.
Changing it can recover that harmonic, but also changes all other harmonic gains.
Dispersion, pitch attack, clank and downstream drive further affect the measured
spectrum. Moving a comb null alone is not proof of a more realistic bass.

A fixed `.17` control was compared with `.2` on 13 existing isolated reference
notes, without fitting other parameters. Fifth-harmonic shape error improved
13/13 early and 10/10 available late windows. Early spectral convergence improved
4/13 and MERT 3/13; late convergence improved 2/10 and MERT 4/10. The common preset
therefore remains unchanged. Nine original default/muted/legato voices at three
sample rates matched the preceding implementation bit for bit. Focused controls,
normal score JSON, constructor/note validation and engine regressions passed
57 tests. These checks cover this readout extension, not full bass realism.
