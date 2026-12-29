"""Fretted electric bass excitation and the short collision with the frets."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from notes.engine.dsp import filt

# DSL string numbers are counted from the highest string, like the guitars.
OPEN = (43, 38, 33, 28)
STIFFNESS_SCALE = (.42, .80, 1.56, 2.16)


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
    'finger': Pluck(1., .047, .007, .75, .85, .005, .60, .04, 1100., .0035, .0),
    'pick': Pluck(.73, .026, .18, 1.65, 1.5, .0025, .80, .58, 3800., .006, .22),
    'mute': Pluck(1.35, .115, .002, .62, .70, .003, .40, .023, 850., .004, 0.),
    'thumb': Pluck(1.565, .019, .27, 1.5, 1.7, .001, 1.35, 2.6, 4600., .006, .48),
    'pop': Pluck(2.08, .016, .42, 1.8, 2.2, .002, 1.7, 3.0, 4200., .009, .65),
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


def excitation(style, ratio):
    """A brighter initial deflection for a pick or a strike against a fret.

    Smoothly suppress the lowest spatial modes while preserving the upper
    string response. The turnover follows the vibrating length.
    """
    if style is STYLES['pick']:
        return (.76, .93)
    if style is STYLES['thumb'] or style is STYLES['pop']:
        h = np.arange(1., 25.)/ratio
        knee, floor = (3.4, .11) if style is STYLES['thumb'] else (3., .25)
        amount = h**2/(h**2+knee**2)
        weight = np.clip((24.-np.arange(1., 25.))/8., 0., 1.)
        return tuple(1.+weight*(1.65*(floor+(1.-floor)*amount)-1.))
    return ()


def attack(y, sr, rng, freq, vel, style, clank):
    """Shape the release, then excite a short series of decreasing collisions.

    After the initial transient the moving string can hit the frets again.
    The half-period spacing depends on the note. All excitation is synthetic.
    """
    t = np.arange(len(y))/sr
    y *= 1.-np.exp(-t/style.attack)
    if style is STYLES['mute']:
        # A quick initial punch dies away before the damped sustain.
        y *= 1.+.67*np.exp(-t/.065)
    if not clank or not len(t):
        return y
    strength = style.impact*(clank/.3)*vel
    # A pulled string travels back toward the fret before first contact.
    lag = .006 if style is STYLES['pop'] else .0025 if style is STYLES['thumb'] else .0007
    for i in range(4 if style.rebound else 1):
        start = round(sr*(lag+i/(2.*freq)))
        n = min(len(y)-start, round(max(.026, 6.*style.contact)*sr))
        if n < 2:
            break
        burst = filt(rng.standard_normal(n), 'bandpass', min(style.center, .39*sr), sr, .85)
        u = t[:n]
        pulse = burst*(1.-np.exp(-u/.00026))*np.exp(-u/style.contact)
        # A low knock accompanies the thumb. Its short duration avoids a
        # second pitched note competing with the vibrating string.
        if style is STYLES['thumb']:
            pulse += 1.55*np.sin(2*np.pi*245.*u)*np.exp(-u/.006)
        if style is STYLES['pop']:
            pulse += .85*np.sin(2*np.pi*175.*u)*np.exp(-u/.005)
        m = min(n, max(2, round(.002*sr)))
        pulse[-m:] *= np.linspace(1., 0., m)
        y[start:start+n] += strength*style.rebound**i*pulse
    return y


def contact_tone(y, sr, style, velocity):
    """Broad loss from soft contact, including the non-periodic attack."""
    if style is STYLES['finger']:
        return filt(y, 'highshelf', 630., sr, .7, -11.+4.*velocity)
    if style is STYLES['mute']:
        return filt(y, 'highshelf', 350., sr, .7, -18.+3.*velocity)
    return y
