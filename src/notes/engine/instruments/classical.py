"""Independently controlled fingerstyle and plectrum strokes on nylon strings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from notes.engine.articulation import _string_group, pitch_curve
from notes.engine.base import Instrument, RenderContext, Voice
from notes.engine.effects.classical_pair import ClassicalPair
from notes.engine.hammer import _block_mode
from notes.engine.instruments.steel import _check
from notes.engine.instruments.strings import _STANDARD_TUNING, _gate
from notes.engine.nylon import ANCHOR, EARLY, hand_sound, modal_response, preparation
from notes.engine.open_strings import validate_sympathetic
from notes.engine.registry import register_instrument

MAX_LEAD = 0.035


def _technique(value):
    if not isinstance(value, str) or value not in ("finger", "pick"):
        raise ValueError("technique must be finger or pick")
    return value


@register_instrument("classical_guitar")
@dataclass(frozen=True, kw_only=True)
class ClassicalGuitar(Instrument):
    """Nylon-string acoustic guitar with separate touch and velocity controls.

    technique is 'finger' or 'pick', globally or per note. The middle
    dynamic is .60 for both techniques and the firm pick is .90. At other
    velocities the response is interpolated or extrapolated. Choose a
    string explicitly (1 high E through 6 low E) to damp its previous note.
    pick_position is measured from the bridge in open-string lengths.
    pick_hardness, contact and pick_lead in seconds are also per-note.
    register_balance gently brings high notes forward without moving
    the air resonances. Zero keeps the measured register differences.
    width controls stereo radiation after summing the strings.
    """

    program: int | None = 24
    technique: str = "finger"
    pick_position: float = 0.20
    pick_hardness: float = 0.50
    contact: float = 1.0
    pick_lead: float | None = None
    register_balance: float = 0.0
    polarization: float = 0.24
    sustain: float = 1.0
    release: float = 0.095
    level: float = 1.0
    damp_replucks: bool = True
    sympathetic: float = 0.0
    width: float = 1.0

    @classmethod
    def soft_pick(cls, **overrides):
        """A softer plectrum, even register and reduced soundboard thump.

        Global settings selected on the even MIDI keys of the FreePats
        Spanish classical guitar. The original playing technique is unknown.
        """
        settings = dict(technique="pick", pick_hardness=0.12, register_balance=1.0, contact=0.25)
        return cls(**{**settings, **overrides})

    def __post_init__(self):
        _technique(self.technique)
        validate_sympathetic(self)
        if not isinstance(self.damp_replucks, bool):
            raise ValueError("damp_replucks must be boolean")
        if self.pick_lead is not None:
            object.__setattr__(self, "pick_lead", _check("pick_lead", self.pick_lead, 0.0, MAX_LEAD))
        for name, lo, hi in (
            ("pick_position", 0.01, 0.5),
            ("pick_hardness", 0.0, 1.0),
            ("contact", 0.0, 3.0),
            ("register_balance", 0.0, 1.0),
            ("width", 0.0, 1.5),
            ("polarization", 0.0, 0.8),
            ("sustain", 0.1, 5.0),
            ("release", 0.001, 3.0),
            ("level", 0.0, 4.0),
        ):
            object.__setattr__(self, name, _check(name, getattr(self, name), lo, hi))

    def lead_time(self):
        return MAX_LEAD

    def inserts(self):
        return (ClassicalPair(width=self.width),) if self.width else ()

    def release_time(self):
        return self.release

    def choke_group_for(self, pitch, params):
        return _string_group(params.get("string")) if self.damp_replucks else None

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator):
        return self.voice_with_lead(v, ctx, rng)[1]

    def voice_with_lead(self, v, ctx, rng):
        p = v.params
        auto = next((k for k, key in enumerate(reversed(_STANDARD_TUNING), 1) if key <= v.pitch), 6)
        string = p.get("string", auto)
        if type(string) is not int or not 1 <= string <= 6:
            raise ValueError("string must be an integer from 1 to 6")
        wire = string - 1
        fret = float(np.clip(v.pitch - _STANDARD_TUNING[6 - string], 0.0, 19.0))
        finger = _technique(p.get("technique", self.technique)) == "finger"
        pick = _check("pick_position", p.get("pick_position", self.pick_position), 0.01, 0.5)
        touch = _check("pick_hardness", p.get("pick_hardness", self.pick_hardness), 0.0, 1.0)
        contact = _check("contact", p.get("contact", self.contact), 0.0, 3.0)
        legato = bool(p.get("legato", False))
        length = p.get("pick_lead", self.pick_lead)
        if length is not None:
            length = _check("pick_lead", length, 0.0, MAX_LEAD)
        sr = ctx.sr
        gate = ctx.samples(v.dur)
        n = gate + ctx.samples(self.release)
        if not v.vel or not gate or not self.level:
            return None, np.zeros(n)
        t = np.arange(n) / sr
        curve = pitch_curve(p, n, sr, vibrato_shape="push", rng=rng)
        if curve is not None:
            ratio = np.exp2(curve / 12.0)
            if not np.isfinite(ratio).all() or np.any(ratio <= 0):
                raise ValueError("invalid pitch curve")
            clock = (np.cumsum(ratio) - ratio) / sr
        h, freq, db, rate, front, trim = modal_response(wire, fret, v.freq, v.vel, finger, sr)
        position = np.clip(pick * 2.0 ** (fret / 17.0) + rng.normal(0.0, 0.004), 0.01, 0.88)
        comb = np.sin(np.pi * h * position)
        db += 10.0 * np.log10(0.48 + 1.04 * comb**2)
        db += (touch - 0.5 - 0.32 * legato) * 4.5 * np.minimum(4.0, np.log2(h))
        db += rng.normal(0.0, 1.05, len(h)) + self.register_balance * trim
        gain = np.copysign(10.0 ** (db / 20.0), comb)
        rate = rate * rng.uniform(0.91, 1.09, len(h)) / self.sustain
        fast = np.exp(-t / EARLY) - np.exp(-ANCHOR / EARLY)
        y = np.zeros(n)
        for k, f in enumerate(freq):
            # Two polarizations share the same pitch path and have different losses.
            angle = rng.normal(0.0, 0.71)
            cross = angle + rng.uniform(-np.pi, np.pi)
            delta = np.exp2(rng.uniform(-1.6, 1.6) / 1200.0)
            w = 2 * np.pi * f
            loss = rate[k]
            if curve is None:
                wave = _block_mode(n, sr, 0.0, w, np.exp(1j * angle), 60.0 / loss)
                if self.polarization:
                    wave += _block_mode(n, sr, 0.0, w * delta, self.polarization * np.exp(1j * cross), 76.0 / loss)
                wave *= min(1.0, (0.47 - f / sr) / 0.07)
            else:
                wave = np.cos(w * clock + angle) * np.exp(-np.log(10.0) / 20.0 * loss * t)
                if self.polarization:
                    wave += (
                        self.polarization
                        * np.cos(w * delta * clock + cross)
                        * np.exp(-np.log(1000.0) / 76.0 * loss * t)
                    )
                wave *= np.clip((0.47 - f * ratio / sr) / 0.07, 0.0, 1.0)
            y += gain[k] * wave * np.exp(np.log(10.0) / 20.0 * (ANCHOR * loss + front[k] * fast))
        lead = None
        if legato:
            y *= 0.67 * (1.0 - np.exp(-t / 0.0075))
        else:
            y *= 1.0 - np.exp(-t / (0.0027 if finger else 0.00145))
            if contact:
                hand = np.random.default_rng(rng.integers(0, 2**63))
                transient = hand_sound(n, sr, wire, finger, v.vel, contact, rng)
                y[: len(transient)] += transient
                if length is None:
                    length = hand.uniform(0.002, 0.010) if finger else hand.uniform(0.005, 0.016)
                lead = preparation(sr, length, v.freq, v.vel, np.linalg.norm(gain) * self.level * contact, hand)
            # Delay the peak while keeping the string release at the scored onset.
            depth = 0.45 if finger else np.interp(v.vel, (0.60, 0.90), (0.74, 0.89))
            y *= 1.0 - depth * np.exp(-t / 0.009)
        return lead, self.level * y * _gate(gate, n, sr, self.release)
