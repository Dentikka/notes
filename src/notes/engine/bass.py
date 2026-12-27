"""Fretted electric bass excitation and the short collision with the frets."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from notes.engine.dsp import filt

# DSL string numbers are counted from the highest string, like the guitars.
OPEN = (43, 38, 33, 28)


@dataclass(frozen=True)
class Pluck:
    position: float  # multiplier of the instrument's nominal plucking distance
    width: float     # effective spatial standard deviation / open length
    edge: float      # unrounded fraction of the excitation
    hardness: float
    treble: float
    attack: float
    pitch: float
    impact: float
    center: float
    contact: float
    rebound: float


# Empirical controls, not measured finger widths or fret positions.
STYLES = {
    'finger': Pluck(1., .037, .025, .75, .85, .007, .60, .065, 1100., .0035, .0),
    'pick': Pluck(.73, .026, .18, 1.65, 1.5, .0025, .80, .33, 2600., .0025, .07),
    'mute': Pluck(1.35, .074, .008, .62, .70, .004, .40, .045, 850., .004, 0.),
    'thumb': Pluck(1.75, .018, .34, 1.5, 1.7, .001, 1.35, .98, 2700., .002, .32),
    'pop': Pluck(2.12, .016, .52, 1.8, 2.2, .002, 1.7, 1.15, 3500., .003, .50),
}


def technique(value):
    if not isinstance(value, str) or (value != 'legacy' and value not in STYLES):
        raise ValueError('technique must be legacy, finger, pick, mute, thumb or pop')
    return value


def length_ratio(pitch, string):
    """Nominal 4-string fret geometry. Slides and intonation are a later readout."""
    if string is not None:
        if type(string) is not int or not 1 <= string <= 4:
            raise ValueError('bass string must be an integer from 1 to 4, G to E')
        opened = OPEN[string-1]
        if not 0 <= pitch-opened <= 24:
            raise ValueError('bass note is outside frets 0..24 on the assigned string')
    else:
        opened = next((k for k in OPEN if k <= pitch), OPEN[-1])
    return 2.**(-np.clip(pitch-opened, 0., 24.)/12.)


def attack(y, sr, rng, freq, vel, style, clank):
    """Shape the release, then excite a short series of decreasing collisions.

    After the initial transient the moving string can hit the frets again.
    The half-period spacing depends on the note. All excitation is synthetic.
    """
    t = np.arange(len(y))/sr
    y *= 1.-np.exp(-t/style.attack)
    if not clank or not len(t):
        return y
    strength = style.impact*(clank/.3)*vel
    for i in range(4 if style.rebound else 1):
        start = round(sr*(.0007+i/(2.*freq)))
        n = min(len(y)-start, round(.026*sr))
        if n < 2:
            break
        burst = filt(rng.standard_normal(n), 'bandpass', min(style.center, .39*sr), sr, .85)
        u = t[:n]
        pulse = burst*(1.-np.exp(-u/.00026))*np.exp(-u/style.contact)
        # A low knock accompanies the thumb. Its short duration avoids a
        # second pitched note competing with the vibrating string.
        if style is STYLES['thumb']:
            pulse += .6*np.sin(2*np.pi*310.*u)*np.exp(-u/.0035)
        y[start:start+n] += strength*style.rebound**i*pulse
    return y
