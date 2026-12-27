"""Pitch and touch interpolation of bounded magnitude profiles."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from notes.engine.articulation import _string_group
from notes.engine.base import Effect, Instrument, RenderContext, Voice
from notes.engine.effects.tone import Filter
from notes.engine.instruments.spectral import SpectralTone
from notes.engine.registry import register_instrument
from notes.engine.spectral import SpectralProfile


def _bracket(axis, value):
    if not np.isfinite(value):
        raise ValueError('spectral coordinate must be finite')
    if value <= axis[0]:
        return [(0, 1.)]
    if value >= axis[-1]:
        return [(len(axis)-1, 1.)]
    i = bisect_right(axis, value)
    w = (value-axis[i-1])/(axis[i]-axis[i-1])
    return [(i-1, 1.-w), (i, w)] if w else [(i-1, 1.)]


def _warp_power(profile, target_hz, mix):
    """Blend harmonic and fixed-Hz upper envelopes, conserving energy per knot."""
    power = np.square(profile.amplitudes)
    if mix == 0. or len(power) == 1:
        return power
    axis = np.asarray(profile.ratios)*profile.reference_hz
    # Taper one partial beyond the measured band. A hard zero at the last
    # bin would make a tiny pitch increment erase that partial abruptly.
    axis = np.r_[axis, axis[-1]+profile.reference_hz]
    warped = np.stack([np.interp(target_hz, axis, np.r_[p, 0.]) for p in power.T], axis=1)
    # Keep the fundamental. Move progressively towards fixed-Hz coloration
    # in the upper spectrum. No energy is added to silent knots.
    weight = mix*np.clip((target_hz-300.)/500., 0., 1.)
    weight[0] = 0.
    movable = weight[:, None]*power
    shifted = weight[:, None]*warped
    energy = shifted.sum(axis=0)
    scale = np.divide(movable.sum(axis=0), energy, out=np.ones_like(energy), where=energy > 0)
    return power - movable + np.where(energy > 0, shifted*scale, movable)


@register_instrument('spectral_bank')
@dataclass(frozen=True, kw_only=True)
class SpectralBank(Instrument):
    """One oscillator set per note, driven by a grid of timbres.

    By default each velocity row has the same increasing pitches. Set
    independent_pitches to bracket and clamp pitch separately in each row.
    All anchors must have
    corresponding partials, knot times and noise bands. Pitch and velocity
    select neighbours at note onset. Outside the grid the timbre
    clamps, but the voice still follows the score pitch, articulation and gain.
    formant_mix in [0, 1] holds some upper spectral coloration at absolute Hz.
    Optional unison adds a detuned partner to each partial before mixing noise.
    output_lowpass sets an eighth-order Butterworth cutoff after the voice sum.

    Optional string_numbers parallels layers with string IDs 1..6. Multiple
    strings can then have the same pitch. With an explicit string the bank
    brackets only its own velocity layers and pitches. string_mix interpolates
    between the pooled (0) and string-specific (1) powers. Missing or unknown
    strings use pooled profiles with equal votes per string at each pitch.
    damp_replucks stops earlier voices on a repeated explicit string.
    """

    layers: tuple[tuple[SpectralProfile, ...], ...] = ((SpectralProfile(),),)
    velocities: tuple[float, ...] = (.7,)
    independent_pitches: bool = False
    string_numbers: tuple[tuple[int, ...], ...] = ()
    string_mix: float = 1.
    damp_replucks: bool = False
    formant_mix: float = 0.
    output_lowpass: float | None = None
    unison_cents: float = 4.
    unison_gain: float = 0.
    release: float = .12
    level: float = 1.
    velocity_reference: float = .7
    velocity_power: float = 1.7

    def __post_init__(self):
        if (not isinstance(self.velocities, (tuple, list)) or not 1 <= len(self.velocities) <= 16
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1
                       for v in self.velocities) or np.any(np.diff(self.velocities) <= 0)):
            raise ValueError('expected 1..16 increasing velocities in [0, 1]')
        if (not isinstance(self.layers, (tuple, list)) or len(self.layers) != len(self.velocities)
                or any(not isinstance(row, (tuple, list)) or not 1 <= len(row) <= 128 for row in self.layers)):
            raise ValueError('expected one layer of 1..128 profiles per velocity')
        layers = tuple(tuple(SpectralProfile.from_dict(p) if isinstance(p, Mapping) else p
                             for p in row) for row in self.layers)
        if not all(isinstance(p, SpectralProfile) for row in layers for p in row):
            raise ValueError('expected numeric spectral profiles')
        if not isinstance(self.independent_pitches, bool):
            raise ValueError('independent_pitches must be boolean')
        if not isinstance(self.damp_replucks, bool):
            raise ValueError('damp_replucks must be boolean')
        labels = self.string_numbers
        if not isinstance(labels, (list, tuple)) or (labels and len(labels) != len(layers)):
            raise ValueError('string_numbers must parallel layers')
        for i, ids in enumerate(labels):
            if (not isinstance(ids, (list, tuple)) or len(ids) != len(layers[i])
                    or any(type(s) is not int or not 1 <= s <= 6 for s in ids)):
                raise ValueError('string_numbers needs one integer 1..6 per anchor')
        labels = tuple(tuple(row) for row in labels)
        object.__setattr__(self, 'string_numbers', labels)
        pitches = tuple(p.pitch for p in layers[0])
        first = layers[0][0]
        for i, row in enumerate(layers):
            axis = tuple(p.pitch for p in row)
            ids = labels[i] if labels else (0,)*len(row)
            if len(set(zip(axis, ids, strict=True))) != len(row):
                raise ValueError('duplicate pitch and string on pitch axis')
            if np.any(np.diff(axis) < 0) or (not self.independent_pitches and axis != pitches):
                raise ValueError('each layer needs an increasing pitch axis, shared unless independent_pitches')
            if labels and not self.independent_pitches and ids != labels[0]:
                raise ValueError('string layout must match unless independent_pitches is enabled')
            for p in row:
                if (p.times != first.times or p.noise_bands != first.noise_bands
                        or not np.array_equal(np.rint(p.ratios), np.rint(first.ratios))):
                    raise ValueError('incompatible partial, noise or time grid')
        for name, lo, hi in [('formant_mix', 0., 1.), ('unison_gain', 0., 1.), ('unison_cents', 0., 50.),
                             ('output_lowpass', 10., 96000.), ('string_mix', 0., 1.)]:
            value = getattr(self, name)
            if name == 'output_lowpass' and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
                raise ValueError(f'{name} must be in [{lo}, {hi}]')
        object.__setattr__(self, 'layers', layers)
        object.__setattr__(self, 'velocities', tuple(self.velocities))
        self._tone(first)  # Share validation of release, gain and velocity with the renderer.

    def _tone(self, profile):
        return SpectralTone(profile=profile, release=self.release, level=self.level,
                            velocity_reference=self.velocity_reference, velocity_power=self.velocity_power)

    def to_spec(self) -> dict[str, Any]:
        spec = super().to_spec()
        spec['layers'] = [[p.to_dict() for p in row] for row in self.layers]
        return spec

    def release_time(self):
        return self.release

    def inserts(self) -> tuple[Effect, ...]:
        if self.output_lowpass is None:
            return ()
        return tuple(Filter(kind='lowpass', cutoff=self.output_lowpass,
                            q=float(.5/np.cos(np.pi*(2*i+1)/16))) for i in range(4))

    def choke_group_for(self, pitch, params):
        return _string_group(params.get("string")) if self.damp_replucks else None

    def _neighbours(self, pitch, velocity, string):
        rows = [i for i in range(len(self.layers)) if string is None or string in self.string_numbers[i]]
        for index, u in _bracket(tuple(self.velocities[i] for i in rows), velocity):
            i = rows[index]
            grouped = {}
            for j, p in enumerate(self.layers[i]):
                if string is None or self.string_numbers[i][j] == string:
                    grouped.setdefault(p.pitch, []).append(p)
            keys = tuple(grouped)
            for j, w in _bracket(keys, pitch):
                group = grouped[keys[j]]
                for p in group:
                    yield p, u*w/len(group)

    def profile_at(self, pitch: float, velocity: float, *, string: int | None = None) -> SpectralProfile:
        mix = 0.
        if self.string_numbers and string is not None:
            _string_group(string)
            if any(string in row for row in self.string_numbers):
                mix = self.string_mix
        points = [(p, w*weight) for s, weight in ((None, 1.-mix), (string, mix)) if weight > 0
                  for p, w in self._neighbours(pitch, velocity, s)]
        if all(p is points[0][0] for p, _ in points):
            return points[0][0]
        first = points[0][0]
        ratios = np.exp(sum(w*np.log(p.ratios) for p, w in points))
        hz = np.exp(sum(w*np.log(p.reference_hz) for p, w in points))
        power = sum(w*_warp_power(p, ratios*hz, self.formant_mix) for p, w in points)
        noise = sum(w*np.square(p.noise_rms) for p, w in points)
        return SpectralProfile(pitch=sum(w*p.pitch for p, w in points), reference_hz=hz,
                               ratios=ratios, times=first.times, amplitudes=np.sqrt(power),
                               noise_bands=first.noise_bands, noise_rms=np.sqrt(noise))

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        tone = self._tone(self.profile_at(v.pitch, v.vel, string=v.params.get('string')))
        return tone._render(v, ctx, rng, unison_cents=self.unison_cents, unison_gain=self.unison_gain)
