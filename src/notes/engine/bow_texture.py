"""Correlated, band-limited variations of sustained bowed strings.

The slow controls are shared across modes. Shorter contact fluctuations
move neighbouring modes together, without independent pitch changes.
No recording, phase trajectory or loop is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import firwin2, lfilter, oaconvolve


def _knots(time, spacing, channels, seed):
    """Continuous random controls with a duration-independent prefix."""
    index = time / spacing
    left = np.floor(index).astype(int)
    blend = (index - left)[:, None]
    blend *= blend * (3.0 - 2.0 * blend)
    rng = np.random.default_rng(seed)
    values = np.clip(rng.normal(size=(int(left[-1]) + 2, channels)), -2.8, 2.8)
    return values[left] + blend * (values[left + 1] - values[left])


@dataclass
class Stroke:
    time: np.ndarray
    gain: np.ndarray
    pitch: np.ndarray
    level: np.ndarray
    rosin: np.ndarray


def variations(t, freq, touch, amount, rng, *, cello, concert, color=0.0, detail=0.0):
    """Slow bow travel plus faster variations near the slipping contact.

    Controls are generated every 5 ms, with a final knot just beyond
    the end. Smooth component weights depend on register and dynamics.
    """
    dt = 0.005
    time = np.arange(int(np.ceil(t[-1] / dt)) + 2) * dt
    level = np.interp(time, t, touch) if np.ndim(touch) else np.full(len(time), touch)
    pitch = 69.0 + 12.0 * np.log2(np.interp(time, t, freq) / 440.0)
    seeds = rng.integers(0, 2**63, size=3)
    slow = _knots(time, 0.307 if cello else 0.232, 84, seeds[0])
    medium = _knots(time, 0.092 if cello else 0.073, 84, seeds[1])
    quick = _knots(time, 0.032 if cello else 0.026, 84, seeds[2])
    if cello:
        rate = np.interp(level, (0.35, 0.65, 0.90), (1.24, 1.0, 0.87))
        # A small pitch excursion is coupled to the stroke. The high
        # partials can continue to move while the fundamental is stable.
        travel = 0.77 * slow + 0.49 * medium + 0.28 * quick
        offset = rate * (0.69 * slow[:, 1] + 0.66 * medium[:, 1] + 0.49 * quick[:, 1] - 0.31 * slow[:, 0])
        amplitude = 0.70 * slow[:, 0] + 0.25 * medium[:, 0] + 0.15 * quick[:, 0]
        register = np.clip((pitch - 42.0) / 23.0, 0.0, 1.0)
        scale = 0.98 + 0.57 * register
        h = np.arange(1.0, 81.0)
        gain = np.interp(
            h, (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 30.0), (0.22, 0.38, 0.53, 0.73, 1.26, 1.82, 2.42, 2.59)
        )
        tilt = 0.67 * travel[:, 2] - 0.53 * travel[:, 0]
        colour = 0.63
        if detail:
            # Short contact changes are more prominent in upper partials.
            # Reuse the same contact motion so changing this control does
            # not move the bow or reseed the friction noise.
            offset += detail * rate * (.24 * quick[:, 1] - .15 * slow[:, 1] + .10 * slow[:, 0])
            amplitude -= detail * (.08 * medium[:, 0] + .062 * quick[:, 0])
            upper = np.interp(h, (5., 8., 12., 22.), (0., 1., .45, 0.))
            travel[:, 4:] += detail * upper * (.23 * quick[:, 4:] - .09 * slow[:, 4:])
            gain *= 1. + detail * np.interp(h, (1., 3., 5., 8., 12.), (-.10, -.10, -.20, .17, 0.))
            colour -= .10 * detail
    else:
        rate = np.interp(level, (0.35, 0.5, 0.65, 0.9), (1.58, 1.1, 0.94, 0.87))
        travel = 0.64 * slow + 0.52 * medium + 0.45 * quick
        register = np.clip((pitch - 74.0) / 24.0, 0.0, 1.0)
        scale = 1.0 + 0.65 * register
        if concert:
            offset = (0.62 + 0.95 * register) * (0.71 * slow[:, 1] + 0.34 * quick[:, 1] + 0.36 * slow[:, 0])
        else:
            offset = (1.34 + 0.85 * register) * (0.72 * slow[:, 1] + 0.71 * medium[:, 1] + 0.44 * quick[:, 1])
        offset *= rate * (1.0 - 0.2 * color)
        amplitude = (0.40 * slow[:, 0] + 0.22 * medium[:, 0] + 0.27 * quick[:, 0]) * (1.0 - 0.72 * color)
        h = np.arange(1.0, 81.0)
        gain = np.interp(
            h, (1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 18.0, 30.0), (0.26, 0.46, 0.61, 0.92, 1.29, 1.70, 2.14, 2.34)
        )
        tilt = travel[:, 2]
        colour = 0.55
    # A common tilt and local contributions. No component drives an
    # entire string independently of touch or survives a silent voice.
    local = travel[:, 4:]
    near = np.concatenate([local[:, :1], local[:, :-1]], axis=1)
    local = 0.90 * local + 0.23 * near
    linked = (1.0 - np.exp(-0.4 * (h - 1.0))) * colour
    shared = tilt[:, None] * linked + (1.0 - linked**2) ** 0.5 * local
    db = shared * gain * (amount * rate * scale)[:, None]
    if cello:
        # A small redistribution between the lowest two modes, separate
        # from overall pressure, is most audible on the open strings.
        exchange = (0.32 - .14 * detail) * amount * travel[:, 3]
        db[:, 0] -= exchange
        db[:, 1] += exchange
    # Avoid a systematic level increase from symmetric dB modulation.
    db -= 0.035 * (gain * amount) ** 2
    return Stroke(
        time,
        10.0 ** (np.clip(db, -8.0, 8.0) / 20.0),
        np.clip(amount * offset, -9.0, 9.0),
        10.0 ** (np.clip(amount * amplitude, -3.0, 3.0) / 20.0),
        10.0 ** (np.clip(amount * 1.35 * travel[:, 3], -5.0, 5.0) / 20.0),
    )


def phase_section(value):
    """Validate a second-order all-pass resonance (frequency, decay in seconds)."""
    if not isinstance(value, (tuple, list)) or len(value) not in (0, 2):
        raise ValueError("body_phase expects () or a frequency and decay")
    if not value:
        return ()
    if (any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (float, int, np.floating, np.integer))
            for v in value) or not 100 <= value[0] <= 8000 or not .0001 <= value[1] <= .005):
        raise ValueError("invalid body_phase frequency or decay")
    return tuple(map(float, value))


def rotate(wave, sr, section):
    """Preserve magnitude while changing the relative phase of partials."""
    hz, decay = section
    if hz >= .43*sr or not wave.size:
        return wave
    r = np.exp(-1./(sr*decay))
    a = (1., -2.*r*np.cos(2.*np.pi*hz/sr), r*r)
    return lfilter(a[::-1], a, wave)


def disperse(wave, sr):
    """All-pass sections for phase dispersion, with no static EQ gain.

    The four resonances were selected by crest statistics across the
    stopped and open calibration strokes, without measured phases.
    """
    for hz, decay in ((213.0, 0.00239), (558.0, 0.002163), (1189.0, 0.001998), (1832.0, 0.001241)):
        if hz < 0.43 * sr:
            r = np.exp(-1.0 / (sr * decay))
            a = (1.0, -2.0 * r * np.cos(2.0 * np.pi * hz / sr), r * r)
            wave = lfilter(a[::-1], a, wave)
    return wave


@lru_cache(maxsize=12)
def _surface(sr):
    # Relative noise power by octave. Divide by bandwidth to get
    # the corresponding amplitude density for white input at this rate.
    edges = np.array([80.0, 160.0, 315.0, 630.0, 1250.0, 2500.0, 5000.0, 9000.0])
    levels = np.array([-43.0, -41.0, -44.0, -43.0, -38.0, -46.0, -50.0])
    centers = np.sqrt(edges[1:] * edges[:-1])
    axis = np.r_[0.0, 47.0, centers, 11500.0]
    knots = np.unique(np.r_[axis[axis < sr / 2], sr / 2])
    scale = np.sqrt(0.5 * sr / np.diff(edges)) * 10.0 ** (levels / 20.0)
    bright = np.array([0.0, 0.0, 0.0, 0.0, 0.3, 1.0, 1.0])

    def kernel(weights):
        response = np.interp(knots, axis, np.r_[0.0, 0.0, weights * scale, 0.0])
        return firwin2(2 * max(8, round(0.012 * sr)) + 1, knots, response, fs=sr)

    return kernel(1.0 - bright), kernel(bright)


def friction(excitation, freq, power, sr):
    """Scale the synthetic contact by the local harmonic pressure."""
    low, high = _surface(sr)
    base = oaconvolve(excitation, low, mode="same")
    edge = oaconvolve(excitation, high, mode="same")
    shelf = 10.0 ** (np.interp(freq, (70.0, 160.0, 360.0), (-3.0, 0.0, 3.0)) / 20.0)
    return (base + edge * shelf) * np.sqrt(0.5 * power) / 0.025
