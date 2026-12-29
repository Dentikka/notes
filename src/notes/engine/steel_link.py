"""Short transitions between two stops on one acoustic or electric string.

Only explicitly linked left-hand notes share modal phases. All state is
local to a track render. A new pick or a hand mute ends a chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from notes.engine.base import Voice


@dataclass
class Stop:
    offset: int
    length: int
    previous_velocity: float
    phases: list[tuple[float, float, float]] = field(default_factory=list)
    rms: float = 0.0
    previous_pitch: float = 0.0
    electric_modes: dict[int, tuple[float, float, float]] = field(default_factory=dict)

    def rise(self):
        return np.sin(np.linspace(0.0, np.pi / 2, self.length)) ** 2

    def depart(self, sound, sr):
        start = self.offset
        self.rms = float(np.sqrt(np.mean(sound[max(0, start - round(0.04 * sr)) : start] ** 2)))
        sound[start : start + self.length] *= 1.0 - self.rise()

    def arrive(self, sound, sr, velocity, target=.92, *, level_db=None):
        # Keep the new attack close to the pressure present just before
        # the stop, but allow a left-hand accent or a soft pull-off.
        segment = sound[: round(0.04 * sr)]
        level = np.sqrt(np.mean(segment**2))
        relative = np.clip(velocity / self.previous_velocity, 0.4, 1.8)
        gain = np.clip(target * self.rms * relative / max(level, 1.0e-12), 0.44, 1.75)
        if level_db is not None:
            # A measured arrival replaces both the generic target and the
            # relative touch. Limit boost on a nearly silent destination.
            gain = min(4., 10.**(level_db/20.) * self.rms / max(level, 1.0e-12))
        sound *= gain
        sound[: self.length] *= self.rise()


@dataclass(frozen=True)
class LinkedPluck(Voice):
    incoming: Stop | None = None
    outgoing: Stop | None = None


def links(events, tempo, ctx, cuts, *, electric=False):
    """Match an explicitly numbered idle-free string, respecting event cuts."""
    previous = {}
    incoming = {}
    outgoing = {}
    for i, e in enumerate(events):
        string = e.param("string")
        if type(string) is not int or not 1 <= string <= 6:
            continue
        j = previous.get(string)
        previous[string] = i
        if j is None or not e.vel or not e.param("legato", False) or cuts.get(j) != e.time:
            continue
        old = events[j]
        if electric and (old.param("palm_mute") or e.param("palm_mute") or e.pitch == old.pitch):
            continue
        if not old.vel or string in e.param("damp_strings", ()):
            continue
        onset = tempo.seconds(e.time)
        gap = onset - tempo.seconds(old.end)
        delta = ctx.samples(onset) - ctx.samples(tempo.seconds(old.time))
        # Never stretch a deliberate rest or overlap a second transition.
        end = min(e.end, cuts.get(i, e.end))
        room = ctx.samples(tempo.seconds(end)) - ctx.samples(onset)
        width = min(ctx.samples(0.009), room // 3, delta // 3)
        if gap > 0.025 + 1.0e-12 or width < ctx.samples(0.002):
            continue
        incoming[i] = outgoing[j] = Stop(delta, width, old.vel)
    return incoming, outgoing
