"""End of a cello bow. Shapes are in dB relative to the sustained tone.

Based on aggregate level envelopes of stopped notes from Good-sounds
(pack 22/45, CC BY 4.0, https://zenodo.org/records/4588740). No recorded
signals, phase data or per-note lookup. End time is the score release.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Lift:
    start: int
    bass: np.ndarray
    body: np.ndarray
    edge: np.ndarray
    friction: np.ndarray

    def damp(self, partial, frequency):
        """Blend the ring of the lowest modes into the faster upper decay."""
        if frequency <= 400:
            gain = self.bass
        elif frequency < 780:
            gain = self.bass + (self.body - self.bass) * ((frequency - 400) / 380)
        elif frequency <= 1250:
            gain = self.body
        elif frequency < 2100:
            gain = self.body + (self.edge - self.body) * ((frequency - 1250) / 850)
        else:
            gain = self.edge
        partial[self.start :] *= gain


def ending(params, default):
    """Duration for a whole bow gesture. Score timing stays unchanged."""
    if "bow_end" not in params:
        return default
    name = params["bow_end"]
    if not isinstance(name, str) or name not in ("stop", "lift", "ring"):
        raise ValueError("bow_end must be stop, lift or ring")
    return {"stop": 0.18, "lift": 0.48, "ring": 0.82}[name]


def lift(t, gate, release, frequency, amount, *, ring=False):
    """Slow the bow before note-off, then let the string ring after release."""
    lead = min(0.30, gate * 0.32)
    start = int(np.searchsorted(t, gate - lead))
    x = t[start:] - gate
    age = np.where(x < 0, x * (0.30 / max(lead, 1.0e-6)), x * (0.82 / release))
    knots = (-0.30, -0.14, -0.05, 0.0, 0.04, 0.09, 0.16, 0.28, 0.44, 0.60, 0.82)
    low = (0.0, -1.6, -3.3, -4.8, -7.0, -10.5, -13.0, -16.0, -20.0, -25.0, -48.0)
    high = (0.0, -1.8, -3.5, -5.0, -7.5, -11.0, -15.5, -21.0, -26.0, -34.0, -55.0)
    register = np.clip(np.log2(frequency / 130.0) / 1.35, 0.0, 1.0)

    # Crossfade amplitudes, preserving the original ADSR endpoint at
    # intermediate settings. Only the free vibration receives a long fade.
    stop = np.clip(x / release, 0.0, 1.0)
    legacy = np.expm1(5.0 * (1.0 - stop)) / np.expm1(5.0)
    fade = np.clip((release - x) / min(0.048, release), 0.0, 1.0) ** 2

    def gain(level, advance=0.):
        # A lifted bow loses its friction component before the low
        # string has finished ringing. Preserve the start of the taper.
        clock = age
        if ring and advance:
            clock = age + advance * np.clip((age + .18) / .16, 0., 1.)
        ringing = np.exp(np.interp(clock, knots, level) * (np.log(10.0) / 20.0))
        return (1.0 - amount) * legacy + amount * ringing * fade

    return Lift(
        start,
        gain(np.array(low) + register * np.subtract(high, low)),
        gain((0.0, -2.0, -3.8, -6.0, -9.0, -15.0, -24.0, -37.0, -47.0, -54.0, -65.0), .039),
        gain((0.0, -2.2, -4.0, -8.0, -16.0, -29.0, -40.0, -50.0, -55.0, -62.0, -70.0), .065),
        gain((0.0, -3.0, -6.0, -10.0, -21.0, -32.0, -46.0, -56.0, -62.0, -70.0, -80.0), .075),
    )
