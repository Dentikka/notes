"""Short transitions between two stops on one acoustic or electric string.

Only explicitly linked left-hand notes share modal phases. All state is
local to a track render. A new pick or a hand mute ends a chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from notes.engine.base import Voice


def fret_windows(sr, change):
    """Matched 40 ms windows around a fret change at a sample index."""
    width = round(.04*sr)
    a = change-round(.01*sr)
    b = change+round(.015*sr)
    return slice(a-width, a), slice(b, b+width)


@dataclass
class Stop:
    offset: int
    length: int
    previous_velocity: float
    phases: list[tuple[float, float, float]] = field(default_factory=list)
    rms: float = 0.0
    previous_pitch: float = 0.0
    electric_modes: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    next_pitch: float | None = None
    before_rms: float | None = None
    trill_returns: int = 0

    def rise(self):
        return np.sin(np.linspace(0.0, np.pi / 2, self.length)) ** 2

    def depart(self, sound, sr, *, unloading=0., match_level=False):
        start = self.offset
        self.rms = float(np.sqrt(np.mean(sound[max(0, start - round(0.04 * sr)) : start] ** 2)))
        if unloading:
            # The fingertip yields before it leaves the fret. Measure the
            # incoming energy above before damping the end of the old note.
            lead = min(round(.018*sr), start//2)
            u = np.minimum(1., np.arange(lead+self.length)/max(1, lead))
            sound[start-lead:start+self.length] *= 10.**(-1.6*unloading*u*u*(3.-2.*u)/20.)
        sound[start : start + self.length] *= 1.0 - self.rise()
        if match_level:
            before, _ = fret_windows(sr, start)
            if before.start >= 0:
                self.before_rms = float(np.sqrt(np.mean(sound[before]**2)))

    def arrive(self, sound, sr, velocity, target=.92, *, level_db=None, unloading=0., gate=None, floor=.44):
        # Keep the new attack close to the pressure present just before
        # the stop, but allow a left-hand accent or a soft pull-off.
        segment = sound[: round(0.04 * sr)]
        level = np.sqrt(np.mean(segment**2))
        relative = np.clip(velocity / self.previous_velocity, 0.4, 1.8)
        gain = np.clip(target * self.rms * relative / max(level, 1.0e-12), floor, 1.75)
        if unloading:
            # The old gain floor can restore energy a decayed string has
            # already lost. Relax it only on an explicit descending link.
            released = min(gain, .68*self.rms*relative/max(level, 1.e-12))
            gain += unloading*(released-gain)
        if level_db is not None:
            # A measured arrival replaces both the generic target and the
            # relative touch. Limit boost on a nearly silent destination.
            prior = self.rms
            _, after = fret_windows(sr, 0)
            if self.before_rms is not None and gate is not None and after.stop <= min(gate, len(sound)):
                prior = self.before_rms
                level = np.sqrt(np.mean(sound[after]**2))
            gain = min(4., 10.**(level_db/20.) * prior / max(level, 1.0e-12))
        sound *= gain
        sound[: self.length] *= self.rise()


@dataclass(frozen=True)
class LinkedPluck(Voice):
    incoming: Stop | None = None
    outgoing: Stop | None = None


def links(events, tempo, ctx, cuts, *, electric=False, max_gap=.025):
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
        if gap > max_gap + 1.0e-12 or width < ctx.samples(0.002):
            continue
        incoming[i] = outgoing[j] = Stop(delta, width, old.vel, previous_pitch=old.pitch, next_pitch=e.pitch)
        if (electric and j in incoming and incoming[j].previous_pitch == e.pitch
                and abs(old.pitch-e.pitch) <= 2 and delta <= ctx.samples(.25)):
            incoming[i].trill_returns = incoming[j].trill_returns + 1
    return incoming, outgoing
