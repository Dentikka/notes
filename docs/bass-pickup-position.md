# Bass pickup readout position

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
