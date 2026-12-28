"""Interaction between a piano hammer and a still-moving key's strings.

The audio mixer already sums the free tails. Only the displacement at
the contact point is fed back. Each new stroke adds its forced response
to later strikes on the same key. All state belongs to one track render.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from notes.engine.base import Voice
from notes.engine.grand import prompt


def strength(value, name="restrike"):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be finite in [0,1]")
    return float(value)


@dataclass
class Strike:
    """Sample offsets relative to this attack and space for future modal increments."""

    index: int
    times: np.ndarray
    states: np.ndarray
    amount: float
    preparation: float = 0.0
    travel: float = 1.0

    def incident(self, omega):
        """Read residual string velocity and displacement at hammer arrival."""
        state = self.states[self.index, : len(omega)]
        if not np.any(state):
            return None
        return state.real * self.amount, state.imag * (self.amount / omega)

    def transfer(self, omega, q, speed, t60, sr, length, stop, detune, strings, damping, prompt_loss, sustain,
                 partners=None):
        """Evaluate modes at future attacks, including damper and unison history.

        The combined state is velocity + i * angular frequency * displacement.
        Unison partners enter with the same smooth blend as the free readout.
        A change in the number of retained partials leaves higher modes silent.
        """
        start = self.times[self.index]
        end = self.times.searchsorted(start + length)
        first = self.times.searchsorted(start + stop * sr, side="right")
        if first >= end:
            return
        samples = self.times[first:end] - start
        t = samples[:, None] / sr - stop
        decay = np.exp(-np.log(1000.0) * t / t60)
        if prompt_loss is not None:
            decay *= prompt(t, prompt_loss, sustain)
        if damping is not None:
            gate, low, high = damping
            pos = samples - gate
            mask = pos >= 0
            decay[mask, 0] *= low[pos[mask]]
            decay[mask, 1:] *= high[pos[mask], None]
            # Mirror the final 10 ms taper of render_graded.
            fade = min(len(low), round(0.01 * sr))
            if fade:
                decay *= np.clip((length - 1 - samples) / max(1, fade - 1), 0.0, 1.0)[:, None]
        state = speed + 1j * omega * q
        main = state * np.exp(1j * omega * t)
        blend = -np.expm1(-t / 0.06)
        if partners is not None:
            share, ratio = partners
            other = state * np.exp(1j * omega * ratio * t)
            main += share * blend * (other - main)
        elif strings is None:
            other = state * np.exp(1j * omega * 2 ** (detune / 1200.0) * t)
            main += 0.23 * blend * (other - main)
        elif strings > 1:
            partners = np.zeros_like(main)
            for cents in np.linspace(-detune, detune, strings):
                w = omega * 2 ** (cents / 1200.0)
                partners += (speed + 1j * w * q) * np.exp(1j * w * t)
            main += blend * (partners / strings - main)
        self.states[first:end, : len(omega)] += main * decay


@dataclass(frozen=True)
class PianoVoice(Voice):
    strike: Strike | None = None


def hammer_travel(gap, velocity, reset):
    """Fraction of normal launch speed available on a fast, light return.

    The MAPS soft repetition series lose attack energy as key-up gaps
    drop below about 90 ms. Interpolate over the uncertain threshold
    and retain a weak strike even when the key barely lifts.
    """
    soft = np.clip((52. - velocity * 127.) / 21., 0., 1.)
    ready = np.clip((gap - .044) / .062, 0., 1.)
    ready = ready * ready * (3. - 2. * ready)
    return float(1. - .76 * reset * soft * (1. - ready))


def strikes(events, tempo, sr, amount, preparation=0.0, reset=0.0):
    """Allocate O(notes * modes) state. Never mix keys, tracks or concurrent takes."""
    amount = strength(amount)
    preparation = strength(preparation, "repetition_damping")
    reset = strength(reset, "hammer_reset")
    if not amount and not preparation and not reset:
        return {}
    by_key = defaultdict(list)
    for i, e in enumerate(events):
        if e.vel:
            by_key[e.pitch].append((i, round(tempo.seconds(e.time) * sr)))
    plan = {}
    for items in by_key.values():
        if len(items) < 2:
            continue
        times = np.array([t for i, t in items], dtype=np.int64)
        if np.any(np.diff(times) < 0):
            raise ValueError("restrike events must be in time order")
        states = np.zeros((len(items), 64), dtype=complex)
        for j, (i, _) in enumerate(items):
            early = 0.0
            if preparation and j + 1 < len(items):
                # The hand prepares for the next stroke on the same key.
                # The correction peaks where a normal damper delay fills
                # most of the gap. Fade out at ties and long rests, and
                # near the two ends of the damped register.
                gap = (times[j + 1] - round(tempo.seconds(events[i].end) * sr)) / sr
                if 0.0 < gap < 0.17:
                    speed = np.interp(gap, (0., .038, .074, .1, .17), (0., .54, .83, .67, 0.))
                    span = np.interp(events[i].pitch, (27., 45., 75., 88.), (0., 1., 1., 0.))
                    touch = np.clip((events[i].vel * 127.0 - 27.0) / 17.0, 0.0, 1.0)
                    early = preparation * speed * touch * span
            travel = 1.
            if reset and j and times[j] > times[j - 1]:
                previous = events[items[j - 1][0]]
                gap = (times[j] - round(tempo.seconds(previous.end) * sr)) / sr
                # The isolated repeated-key measurements cover separated
                # strokes. Do not penalize ties, overlapping notes or slow
                # legato repeats. Fade out at the undamped and bass extremes.
                interval = (times[j] - times[j - 1]) / sr
                if 0. < gap < .106 and interval < .30:
                    speed = np.interp(interval, (.21, .30), (1., 0.))
                    span = np.interp(events[i].pitch, (30., 45., 82., 89.), (0., 1., 1., 0.))
                    travel = hammer_travel(gap, events[i].vel, reset * span * speed)
            plan[i] = Strike(j, times, states, amount, float(early), travel)
    return plan
