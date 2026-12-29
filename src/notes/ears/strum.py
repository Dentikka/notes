"""Estimate the sweep and pressure of one isolated acoustic chord."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from notes import Song, SteelGuitar, Track, strum
from notes.engine import RenderContext, Voice
from notes.guitar_stroke import STROKES

_SR = 24000


@dataclass(frozen=True)
class StrumFit:
    spread_ms: float
    accent_db: float
    error_db: float
    baseline_db: float

    def spread(self, bpm):
        """Convert the physical duration to beats at the intended tempo."""
        if not np.isfinite(bpm) or bpm <= 0:
            raise ValueError("expected positive tempo")
        return Fraction(str(self.spread_ms))*Fraction(str(bpm))/60000


def _profile(x):
    # Align to the rise of the combined sound. A single pick scrape can
    # produce several peaks, so avoid counting them as individual strings.
    head = x[:min(21600, len(x)//24*24)]
    bands = np.stack([head, sosfilt(butter(2, 500., fs=_SR, output="sos"), head),
                      sosfilt(butter(2, 1800., fs=_SR, btype="high", output="sos"), head)])
    ms = np.mean(bands.reshape(3, -1, 24)**2, axis=2)
    power = np.convolve(ms[0], np.ones(10)/10., mode="same")
    peak = power[:500].max()
    if peak < 1.e-14:
        raise ValueError("silent chord")
    i = int(np.argmax(power >= peak*.016))
    if ms.shape[1] < i+400:
        raise ValueError("need 400 ms after attack")
    energy = ms[:, i:i+400].reshape(3, 40, 10).mean(2)
    decay = []
    for a, b in ((140, 220), (240, 340), (400, 510), (620, 760), (900, 1060), (1250, 1480)):
        if (i+b)*24 > len(x):
            break
        decay.append(np.mean(x[(i+a)*24:(i+b)*24]**2))
    relative = 10*np.log10(np.maximum(1.e-5, np.asarray(decay)/peak))
    return 10*np.log10(np.maximum(1.e-5, energy/peak)), relative[1:]-relative[0]


def fit_strum(audio, sr, frets, *, direction="down", stroke="brush", vel=.63, guitar=None, seed=219):
    """Match one stroke to a known fingering using synthetic candidates.

    Supply clean mono audio with less than 100 ms of leading silence.
    Trim before the next stroke. A sustained take also constrains decay
    up to 1.48 seconds after the attack.
    Pass the result's spread(bpm) and accent_db to strum with the same
    shape, direction, velocity and stroke. Only scalar controls are returned.
    """
    x = np.asarray(audio, dtype=float)
    if type(sr) is not int or sr < 16000 or x.ndim != 1 or len(x) < .4*sr or not np.isfinite(x).all():
        raise ValueError("need finite mono audio at 16000 Hz or higher")
    model = SteelGuitar.concert() if guitar is None else guitar
    if not isinstance(model, SteelGuitar):
        raise ValueError("expected a steel guitar")
    phrase = strum(frets, 2, vel=vel, direction=direction, stroke=stroke)
    events = Song(Track("chord", model)(phrase), bpm=100, sample_rate=_SR).compile().events
    events = sorted(events, key=lambda e: e.time)
    if len(events) < 2:
        raise ValueError("need at least two strings")
    ref, tail = _profile(resample_poly(x[:2*sr], _SR, sr))
    ctx = RenderContext(_SR, 100)
    contacts = []
    wires = np.array([e.param("string") for e in events])
    tilt = abs(wires-wires[0])/abs(wires[-1]-wires[0])
    tilt -= tilt.mean()
    for e in events:
        params = dict(e.params)
        w = params["string"]
        v = Voice(440.*2**((e.pitch-69)/12.), e.pitch, 1.65, vel, params)
        lead, y = model.voice_with_lead(v, ctx, np.random.default_rng(seed+int(e.pitch)*31+w))
        gain = 10**(params.get("source_gain_db", 0.)/20.)
        contacts.append((float(e.time/events[-1].time), lead, y, gain))

    def error(width, accent):
        mix = np.zeros(2*_SR)
        for (position, lead, y, gain), slope in zip(contacts, tilt, strict=True):
            i = round(24*(70+width*position))
            gain *= 10**(accent*slope/20.)
            if lead is not None:
                mix[i-len(lead):i] += gain*lead
            n = min(len(y), len(mix)-i)
            mix[i:i+n] += gain*y[:n]
        shape, decay = _profile(mix)
        delta = abs(shape-ref)
        attack = .65*delta[:, :18].mean()+.35*delta[:, 18:].mean()
        if len(tail) < 3:
            return float(attack)
        return float(.65*attack+.35*abs(decay[:len(tail)]-tail).mean())

    gesture = STROKES.get(f"{stroke}_{direction}")
    initial = float(gesture.spread if gesture else Fraction(1, 16))*600
    baseline = error(initial, 0.)
    best = (baseline, initial, 0.)
    for width in (initial, 24, 34, 55, 75, 100, 135, 175, 225, 275):
        for accent in (0., -5., 5., -10., 10.):
            cost = error(width, accent)
            if cost < best[0]:
                best = (cost, width, accent)
    return StrumFit(float(best[1]), best[2], best[0], baseline)
