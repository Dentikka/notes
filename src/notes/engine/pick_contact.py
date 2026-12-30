"""Hand loading and pick release for a steel acoustic. All times in seconds."""
from __future__ import annotations

import numpy as np

from notes.engine.dsp import filt

MAX_LEAD = .045


def _touch(velocity):
    return np.clip((.63-velocity)/.28, 0., 1.), np.clip((velocity-.63)/.27, 0., 1.)


def preparation(velocity, rng):
    """Sample a gesture duration independently of the release time.

    Contact to strong vibration on the calibration plucks spans 2–6 ms
    for light touches and about 10–36 ms for the other two layers.
    The track clock is locked to the latter event.
    """
    soft, hard = _touch(velocity)
    q = rng.uniform()
    knots = (0., .1, .25, .5, .75, .9, 1.)
    medium = np.interp(q, knots, (.004, .015, .020, .027, .032, .038, .044))
    strong = np.interp(q, knots, (.004, .012, .021, .028, .032, .036, .044))
    return (1.-soft)*((1.-hard)*medium+hard*strong)+soft*(.001+.003*q)


def loading(sr, lead, freq, tension, velocity, string, rng):
    """Quieter movement up to the instant the string slips off the pick.

    tension is the root-sum-square of modal pressure amplitudes. Model
    the air and top, partial motion of the stopped string, and friction.
    Both ends taper, so dropping the prefix at beat zero is safe.
    """
    count = round(sr*lead)
    if count < 3:
        return None
    t = np.arange(count)/sr
    u = t/lead
    force = np.minimum(1., t/.0015)*np.minimum(1., (t[-1]-t)/.0012)
    # Increase the force towards slip. The 2–7 kHz scrape grows more
    # steeply over the last few milliseconds than the air resonance.
    force *= .78+.23*u+.84*u**5
    fraction = np.clip((370.-freq)/200., 0., 1.)
    y = np.zeros(count)
    for f, amp in ((104., .43), (190., .77-.27*fraction), (347., .21),
                   (freq, .24+.52*fraction), (2.*freq, .10)):
        if f < sr*.45:
            y += amp*np.sin((2*np.pi*f)*t+rng.uniform(-np.pi, np.pi))
    friction = filt(rng.normal(size=count), 'lowpass', 2400., sr, .7)
    y += friction*(.14+.24*u+.62*u**5)
    soft, hard = _touch(velocity)
    # Less hand pressure on the first string, more winding noise on the
    # low courses. Keep the low-energy precursor below the string release.
    colour = (1.-hard)*(-2., 0., 0., 0., 0., .5)[string-1]+hard*(-4., -1., -1., -1., 2., 2.)[string-1]
    pressure = 10.**((-26.4+colour+np.clip(rng.normal(0., 2.7), -8., 7.))/20.)
    return y*force*tension*pressure*(1.-.4*soft)


def pick_edge(string, velocity, freq):
    """Upper modal lift and scrape gain in dB, high E first.

    Derived from the 225 training strikes of Meta Steel Guitar v1.0.1.
    The brighter wound-string attack is concentrated below 5 kHz.
    """
    soft, hard = _touch(velocity)
    i = string - 1
    lift = (0., 0., 0., 3., 4., 5.)[i] * (1.-soft)
    lift += hard * (0., 0., 0., 1., 1., .5)[i]
    band = np.interp(freq, (1400., 2100., 3800., 5100.), (0., 1., 1., 0.))
    scrape = (-9., -5., -4., -1., 0., 0.)[i]
    scrape -= hard * (8., 7., 5., 0., 0., 0.)[i] + soft * (0., 1., 4., 1., 3., 4.)[i]
    return lift * band, scrape


def release_contact(n, sr, velocity, pitch, rng, *, scrape_db=0., air_db=0.):
    """Short freely decaying modes of the box and band-limited pick scrape."""
    out = np.zeros(n)
    m = min(n, int(.4*sr))
    if m < 2:
        return out
    t = np.arange(m)/sr
    soft, hard = _touch(velocity)
    treble = np.clip((pitch-48.)/24., 0., 1.)
    air = (.008+.017*soft+.008*hard)*1.23
    if air_db:
        air *= 10.**(air_db/20.)
    top = (.026+.015*soft+.022*hard)*1.21
    # A shared excitation aligns part of the low-frequency pressure pulse.
    # The high modes and the friction burst disappear sooner.
    centre = rng.uniform(.0042, .0070)
    for f, gain, tau in ((104., air, .078), (190., top, .031), (278., .22*top, .016),
                         (351., .16*top, .012), (532., .13*top, .013)):
        phase = rng.normal(0., .44 if f < 250. else 1.)
        out[:m] += gain*rng.uniform(.76, 1.16)*np.exp(-t/tau)*np.cos(2*np.pi*f*(t-centre)+phase)
    out[:m] *= (1.-np.exp(-t/.0017))*(1.+.22*soft*np.exp(-t/.013))
    scrape = filt(rng.normal(size=m), 'highpass', 1300., sr, .7)
    scrape = filt(scrape, 'lowpass', 3200.+5300.*velocity, sr, .7)
    strength = (.0015+.0014*(1.-soft)+.032*hard**2)*(.25+treble)
    if scrape_db:
        strength *= 10.**(scrape_db/20.)
    out[:m] += strength*scrape*(1.-np.exp(-t/.00045))*np.exp(-t/.033)
    return out*min(1., velocity/.35)
