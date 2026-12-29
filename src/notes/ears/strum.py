"""Estimate guitar sweep timing from string contacts or an isolated chord."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from notes import Song, SteelGuitar, Track, strum
from notes.ears.strum_direction import StrumDirection
from notes.engine import RenderContext, Voice
from notes.guitar_stroke import STROKES

_SR = 24000


@dataclass(frozen=True)
class StrumClock:
    """Timing per physical string gap, independent of sound and tempo."""

    direction: str
    gap_ms: float
    curve: float
    strokes: int

    def options(self, frets, bpm):
        """Return strum keywords for a shape at a locally constant tempo."""
        if not np.isfinite(bpm) or bpm <= 0:
            raise ValueError("expected positive tempo")
        active = [i for i, fret in enumerate(frets) if fret is not None]
        if len(frets) != 6 or not active:
            raise ValueError("expected six strings with at least one sounded")
        span = active[-1]-active[0]
        width = Fraction(str(self.gap_ms))*span*Fraction(str(bpm))/60000
        return dict(direction=self.direction, spread=width, sweep_curve=Fraction(str(self.curve)))


def fit_strum_clock(strokes):
    """Estimate timing from sweeps of three to six strings in one direction.

    Each stroke is a sequence of (string, onset_seconds), in playing order.
    String 1 is high E. Estimate one acceleration per stroke, then take
    medians so that longer chords and occasional hesitations do not dominate.
    """
    gaps, curves = [], []
    direction = None
    for stroke in strokes:
        pairs = list(stroke)
        if not 3 <= len(pairs) <= 6:
            raise ValueError("need three to six contacts per stroke")
        wires, times = zip(*pairs, strict=True)
        if any(type(w) is not int or not 1 <= w <= 6 for w in wires):
            raise ValueError("expected strings 1..6")
        steps = np.diff(wires)
        if not (np.all(steps > 0) or np.all(steps < 0)):
            raise ValueError("wire contacts must be strictly monotone")
        way = "down" if steps[0] < 0 else "up"
        if direction is not None and way != direction:
            raise ValueError("fit each direction separately")
        direction = way
        t = np.asarray(times, dtype=float)
        if t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("expected strictly increasing finite onset times")
        width = t[-1]-t[0]
        x = (np.asarray(wires)-wires[0])/(wires[-1]-wires[0])
        basis = x*(1.-x)
        residual = (t-t[0])/width-x
        curves.append((basis @ residual)/(basis @ basis))
        gaps.append(1000.*width/abs(wires[-1]-wires[0]))
    if not gaps:
        raise ValueError("no strokes")
    bend = float(np.clip(np.median(curves), -1., 1.))
    return StrumClock(direction, round(float(np.median(gaps)), 4), round(bend, 5), len(gaps))


@dataclass(frozen=True)
class StrumFit:
    spread_ms: float
    accent_db: float
    error_db: float
    baseline_db: float
    direction: str = "down"
    stroke: str = "brush"
    velocity: float = .63

    def spread(self, bpm):
        """Convert the physical duration to beats at the intended tempo."""
        if not np.isfinite(bpm) or bpm <= 0:
            raise ValueError("expected positive tempo")
        return Fraction(str(self.spread_ms))*Fraction(str(bpm))/60000

    def options(self, bpm):
        """Return the complete strum settings for replay at a local tempo."""
        return dict(spread=self.spread(bpm), accent_db=self.accent_db, direction=self.direction,
                    stroke=self.stroke, vel=self.velocity)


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


def _candidate_error(audio, sr, frets, direction, stroke, vel, guitar, seed):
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

    def error(width, accent, curve=None):
        mix = np.zeros(2*_SR)
        for j, ((position, lead, y, gain), slope) in enumerate(zip(contacts, tilt, strict=True)):
            if curve is not None:
                pos = (wires[j]-wires[0])/(wires[-1]-wires[0])
                position = pos + curve*pos*(1.-pos)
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
    return error, initial, abs(int(wires[-1]-wires[0]))


def fit_strum(audio, sr, frets, *, direction="down", stroke="brush", vel=.63, guitar=None, seed=219,
              min_margin=0.):
    """Match one stroke to a known fingering using synthetic candidates.

    Supply clean mono audio with less than 100 ms of leading silence.
    Trim before the next stroke. A sustained take also constrains decay
    up to 1.48 seconds after the attack.
    Pass a fitted StrumDirection as direction for automatic inference.
    Use result.options(bpm) with the same shape. Only scalar controls are returned.
    """
    if isinstance(direction, StrumDirection):
        direction = direction.predict(audio, sr, min_margin=min_margin)
        if direction is None:
            raise ValueError("ambiguous strum direction")
    elif min_margin:
        raise ValueError("min_margin requires a direction model")
    error, initial, _ = _candidate_error(audio, sr, frets, direction, stroke, vel, guitar, seed)
    baseline = error(initial, 0.)
    best = (baseline, initial, 0.)
    for width in (initial, 24, 34, 55, 75, 100, 135, 175, 225, 275):
        for accent in (0., -5., 5., -10., 10.):
            cost = error(width, accent)
            if cost < best[0]:
                best = (cost, width, accent)
    return StrumFit(float(best[1]), best[2], best[0], baseline, direction, stroke, vel)


@dataclass(frozen=True)
class StrumStyle:
    """Reusable brush stroke. Keep the standard trajectory if it scores best."""

    clock: StrumClock | None
    direction: str
    accent_db: float
    error_db: float
    baseline_db: float

    def options(self, frets, bpm):
        if self.clock is None:
            return dict(direction=self.direction, stroke="brush")
        return dict(self.clock.options(frets, bpm), stroke="brush", accent_db=self.accent_db)


def fit_strum_style(takes, sr, *, direction="down", guitar=None, seed=219):
    """Fit a shared brush trajectory to (frets, velocity, mono audio) rows.

    Use isolated chords in one direction. Each distinct shape contributes
    one vote. Timing is estimated from sound, without contact annotations.
    """
    grid = [(gap, curve, tilt) for gap in (6., 12., 20., 32., 48., 60.)
            for curve in (-.5, 0., .5) for tilt in (0., -6., 6.)]
    groups = {}
    count = 0
    for frets, velocity, audio in takes:
        error, initial, span = _candidate_error(audio, sr, frets, direction, "brush", velocity, guitar, seed+count)
        costs = [error(initial, 0.)]
        costs.extend(error(gap*span, tilt, curve) for gap, curve, tilt in grid)
        groups.setdefault(tuple(frets), []).append(costs)
        count += 1
    if len(groups) < 3:
        raise ValueError("need at least three different chord shapes")
    scores = np.mean([np.mean(group, axis=0) for group in groups.values()], axis=0)
    best = int(np.argmin(scores))
    if not best:
        return StrumStyle(None, direction, 0., float(scores[0]), float(scores[0]))
    gap, curve, tilt = grid[best-1]
    clock = StrumClock(direction, gap, curve, count)
    return StrumStyle(clock, direction, tilt, float(scores[best]), float(scores[0]))
