"""Interaction between a piano hammer and a still-moving key's strings.

The audio mixer already sums the free tails. Only the displacement at
the contact point is fed back. Each new stroke adds its forced response
to later strikes on the same key. All state belongs to one track render.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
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


def repeat_speed(interval, gap, pitch, velocity):
    """Relative launch speed of a soft, separated repetition.

    The early MAPS RE strokes grow as the interval shortens. Keep the
    change local to that regime. At short gaps hammer reset takes over.
    """
    touch = np.clip((50. - velocity*127.) / 40., 0., 1.)
    timing = np.interp(interval, (.23, .38, .52, .71, .91), (0., 1., .78, .43, 0.))
    span = np.interp(pitch, (28., 36., 84., 89.), (0., 1., 1., 0.))
    timing *= np.interp(gap, (.106, .17), (0., 1.))
    return float(.20 * touch * timing * span)


def _alternating(neighbors, pitch, start, end):
    """A nearby key played between repeats is a separate finger gesture.

    Allow two-note chords at the boundaries and bass accompaniment.
    """
    pad = (end - start) * .2
    for step in (-2, -1, 1, 2):
        onsets = neighbors.get(pitch + step, ())
        i = bisect_left(onsets, start + pad)
        if i < len(onsets) and onsets[i] <= end - pad:
            return True
    return False


def rapid_response(interval, gap, pitch, velocity):
    """Relative speed adjustment during a run of quiet same-key strokes.

    The MAPS RE exercises show a brief rise before the short-return
    regime. Fade the rise with short key-up times. Retain some hammer
    motion even when the action is no longer fully resetting.
    """
    soft = np.clip((51. - 127.*velocity)/25., 0., 1.)
    register = np.interp(pitch, (28., 36., 84., 89.), (0., 1., 1., 0.))
    rise = np.interp(interval, (.15, .205, .25, .30, .36), (0., .39, .31, .19, 0.))
    rise *= np.interp(gap, (.065, .10), (0., 1.))
    loss = np.interp(interval, (.104, .13, .16), (.68, .47, 0.))
    loss *= np.interp(gap, (0., .022, .065, .095), (0., 1., 1., 0.))
    return float(soft * register * (rise - loss))


def forte_response(interval, gap, pitch, velocity):
    """Speed loss during the transition to shallow, rapid key returns."""
    force = np.interp(velocity*127., (80., 93.), (0., 1.))
    span = np.interp(pitch, (29., 37., 74., 88.), (0., 1., 1., 0.))
    # Full release and very short partial returns lie outside the measured dip.
    release = np.interp(gap, (.035, .065, .095, .14), (0., 1., 1., 0.))
    speed = np.interp(interval, (.10, .145, .175, .22, .30), (0., .19, .21, .055, 0.))
    return float(force * span * release * speed)


def strikes(events, tempo, sr, amount, preparation=0.0, reset=0.0, repeat_touch=0.0, rapid_touch=0.0,
            escapement=0.0, sustain_pedal=(), *, forte_reset=0.):
    """Allocate O(notes * modes) state. Never mix keys, tracks or concurrent takes."""
    amount = strength(amount)
    preparation = strength(preparation, "repetition_damping")
    reset = strength(reset, "hammer_reset")
    repeat_touch = strength(repeat_touch, "repeat_touch")
    rapid_touch = strength(rapid_touch, "rapid_touch")
    escapement = strength(escapement, "escapement")
    forte_reset = strength(forte_reset, "forte_reset")
    pedal_times = [at for at, depth in sustain_pedal] if escapement or forte_reset else []
    if not amount and not preparation and not reset and not repeat_touch and not rapid_touch and not forte_reset:
        return {}
    by_key = defaultdict(list)
    for i, e in enumerate(events):
        if e.vel:
            by_key[e.pitch].append((i, round(tempo.seconds(e.time) * sr)))
    neighbors = {}
    if repeat_touch or rapid_touch or forte_reset:
        neighbors = {key: [t for _, t in items] for key, items in by_key.items()}
    plan = {}
    for items in by_key.values():
        if len(items) < 2:
            continue
        times = np.array([t for i, t in items], dtype=np.int64)
        if np.any(np.diff(times) < 0):
            raise ValueError("restrike events must be in time order")
        states = np.zeros((len(items), 64), dtype=complex)
        recovery = 0.
        idle = 0.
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
            next_recovery = 0.
            next_idle = 0.
            if (reset or repeat_touch or rapid_touch or forte_reset) and j and times[j] > times[j - 1]:
                previous = events[items[j - 1][0]]
                gap = (times[j] - round(tempo.seconds(previous.end) * sr)) / sr
                # The isolated repeated-key measurements cover separated
                # strokes. Do not penalize ties, overlapping notes or slow
                # legato repeats. Fade out at the undamped and bass extremes.
                interval = (times[j] - times[j - 1]) / sr
                if (repeat_touch and gap > .106
                        and not _alternating(neighbors, events[i].pitch, times[j-1], times[j])):
                    travel += repeat_touch * repeat_speed(interval, gap, events[i].pitch, events[i].vel)
                if reset and 0. < gap < .106 and interval < .30:
                    speed = np.interp(interval, (.21, .30), (1., 0.))
                    span = np.interp(events[i].pitch, (30., 45., 82., 89.), (0., 1., 1., 0.))
                    travel = hammer_travel(gap, events[i].vel, reset * span * speed)
                if (rapid_touch or forte_reset) and j >= 2 and gap > 0. and interval < .36:
                    earlier = events[items[j-2][0]]
                    prior = (times[j-1] - times[j-2]) / sr
                    separated = round(tempo.seconds(earlier.end) * sr) < times[j-1]
                    if (separated and 0. < prior < .45
                            and not _alternating(neighbors, events[i].pitch, times[j-1], times[j])
                            and not _alternating(neighbors, events[i].pitch, times[j-2], times[j-1])):
                        weight = np.interp(prior, (.36, .45), (1., 0.))
                        if forte_reset:
                            pos = bisect_right(pedal_times, previous.end)
                            dry = 1. - sustain_pedal[pos-1][1] if pos else 1.
                            force = min(earlier.vel, previous.vel, events[i].vel)
                            loss = forte_response(interval, gap, events[i].pitch, force)
                            travel *= 1. - forte_reset * dry * weight * loss
                        touch = max(earlier.vel, previous.vel, events[i].vel)
                        change = weight * rapid_response(interval, gap, events[i].pitch, touch)
                        if change < 0.:
                            # Integrate equivalent idle time from weak strokes.
                            # After enough incomplete launches the action can
                            # recover, even in the middle of a continuous run.
                            restored = np.interp(recovery, (.115, .18), (0., 1.))
                            limited = travel * (1. + change)
                            target = limited + restored * (1. - limited)
                            # Leak stored recovery gradually, rather than
                            # restarting a cycle of accents at constant tempo.
                            next_recovery = (recovery + interval * (1. - target)) / (1. + interval/.55)
                            travel += rapid_touch * (target - travel)
                        else:
                            travel *= 1. + rapid_touch * change
                        if escapement:
                            # Quiet, incomplete resets can almost miss the string.
                            # Accumulate effective unloaded time, with leakage so
                            # sustained repetition settles instead of cycling.
                            fast = np.interp(interval, (.121, .139, .16), (1., .60, 0.))
                            short = np.interp(gap, (0., .023, .072, .095), (0., 1., 1., 0.))
                            gentle = np.interp(touch*127., (30., 43., 53.), (1., .52, 0.))
                            span = np.interp(events[i].pitch, (27., 32., 89., 93.), (0., 1., 1., 0.))
                            # Calibrated for released dampers only. Keep the
                            # existing sustained response at full pedal.
                            pos = bisect_right(pedal_times, previous.end)
                            dry = 1. - sustain_pedal[pos-1][1] if pos else 1.
                            load = fast * short * gentle * span * weight
                            if load > 0.:
                                free = np.interp(idle, (.145, .19), (0., 1.))
                                launch = 1. - .97 * load
                                next_idle = (idle + interval * (1. - launch)) / (1. + interval/.5)
                                target = launch + free * (1. - launch)
                                travel += dry * rapid_touch * escapement * (target - travel) * min(1., 4.*load)
            idle = next_idle
            recovery = next_recovery
            plan[i] = Strike(j, times, states, amount, float(early), travel)
    return plan
