"""Acoustic guitar: steel strings heard through a wooden body, six strings or twelve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from notes.engine.articulation import (
    _partial_gain_points,
    _partial_gains,
    _string_group,
    pitch_curve,
    variable_rate_read,
)
from notes.engine.base import Effect, Instrument, RenderContext, Voice
from notes.engine.dsp import delay, vel_gain
from notes.engine.effects.body import _FIXED_LENGTH as _FIXED_BODY_TAIL
from notes.engine.effects.body import _LENGTH as _BODY_TAIL
from notes.engine.effects.body import Body
from notes.engine.effects.tone import Filter
from notes.engine.instruments.strings import (
    _LEGATO_SOFTNESS,
    _STANDARD_TUNING,
    _along,
    _gate,
    _pick_click,
    _t60,
    fret_scale,
)
from notes.engine.registry import register_instrument
from notes.engine.string_model import steel_string

__all__ = ["AcousticGuitar", "NylonGuitar"]

#: Strings 3-6 (G, D, A, low E) of a twelve-string carry an octave string; 1-2 a unison one.
_OCTAVE_COURSES = (3, 4, 5, 6)
_LOWEST_UNISON = 59  # B3: a note without a string below it is on an octave course


@register_instrument("acoustic_guitar")
@dataclass(frozen=True, kw_only=True)
class AcousticGuitar(Instrument):
    """Steel strings (`notes.engine.string_model`) through the guitar's body (`Body`), miked.

    `prompt_decay` optionally shortens the picked polarization relative to sustain;
    `velocity_brightness` couples picking strength to hardness (0 preserves old behaviour).
    `fretting=True` maps a fixed pick position onto the shortened fretted string;
    per-note string=1..6 selects the open string, otherwise the lowest fret is used.
    With damp_replucks=True a new note on the same explicit string fades
    the previous voice out over 5 ms, leaving other strings free to ring.
    `sustain` is the T60 (s) of the fundamental at A3, `treble_decay` that of partials near
    4 kHz, `brightness` the pick's hardness, `pick_position` where it strikes (fraction of the
    string from the bridge; over the sound hole ~0.25); `body` the share of the sound that is
    the body, `body_size` its scale (1: a dreadnought), `diffuse` its dense upper modes. With
    `twelve`, each course has a second string: an octave up on the four lower courses (strings
    3-6 when a note says ``string=``, else below B3), in unison on the two upper ones,
    `course_detune` cents apart and struck `course_lag` s after the thin string (a down stroke
    meets it first), at `octave_level` of the main string. Per-note ``legato=True`` (no pick,
    softer start) and ``vibrato``, ``bend``, ``slide`` as on the electric guitar.

    ``model="coupled"`` opts into a passive string/body boundary; the designed
    body affects modal decay as well as radiation. ``coupling`` scales mobility,
    ``radiation`` moves from bridge velocity (0) toward acceleration (1).
    ``body`` mixes body radiation in waveguide/modal modes; ``excitation``
    selects a readout only in the original waveguide model.
    ``body_phase="minimum"`` optionally concentrates its body's impulse response
    earlier without redesigning the magnitude spectrum; the default is "designed".
    Per-note ``pick_position`` and ``pick_hardness`` override the pluck in either model.
    ``dispersion_fit="bracketed"`` fixes resonance-search failures in the waveguide
    stiffness fit; "legacy" preserves its original waveform. Unused by the other models.
    ``model="modal"`` renders analytic pluck-force modes with zero initial
    velocity and a statically preloaded designed body. Body filtering happens
    inside each voice; bends affect the string before that filter. String losses
    are prescribed, not coupled to body mobility. ``excitation`` and
    ``dispersion_fit`` do not affect this mode; it uses exact modal frequencies.
    Per-note ``stiffness`` may override its inharmonicity coefficient.
    Optional ``force_gains`` supplies up to 80 nonnegative gains (0..16) for the
    initial modal force harmonics, including the body's static preload and both
    polarizations. Missing gains are one. Constructor/per-note controls require
    model="modal". This is an empirical initial-shape correction, not measured
    excitation, output EQ, identified geometry or an accepted realism preset.
    ``body_sampling="fixed"`` converts a single 44.1 kHz procedural body response
    to the output rate with ~3 ms shared latency and a 257 ms tail. This prevents
    the native noise texture from changing between analysis/render sample rates.
    Available in waveguide/modal modes; coupled mechanics use their own body.
    ``force_gain_points=((seconds, gain1, gain2, ...), ...)`` optionally multiplies
    up to 80 modal forces by prescribed curves before body filtering. Times
    stay in output seconds through bends/slides; endpoints hold. Both branches
    and the initial body load use these gains. Static force_gains multiplies
    them; unspecified modes stay one. Constructor/per-note use requires modal.
    These empirical force envelopes do not identify a passive pluck or replace
    the accepted guitar palette. No recorded phases or carriers are used.
    """

    program: int | None = 25
    model: str = "waveguide"
    coupling: float = 0.4
    radiation: float = 0.25
    sustain: float = 7.0
    treble_decay: float = 3.0
    brightness: float = 0.9
    pick_position: float = 0.18
    fretting: bool = False
    damp_replucks: bool = False
    excitation: str = "velocity"
    stiffness: float = 4e-5
    dispersion_fit: str = "legacy"
    polarization: float = 0.3
    prompt_decay: float = 0.0
    velocity_brightness: float = 0.0
    body: float = 1.0
    body_size: float = 1.0
    body_phase: str = "designed"
    diffuse: float = 0.8
    twelve: bool = False
    course_detune: float = 4.0
    course_lag: float = 0.006
    octave_level: float = 0.6
    pick_noise: float = 0.15
    release: float = 0.08
    level: float = 0.25
    force_gains: tuple[float, ...] = ()
    body_sampling: str = "native"
    force_gain_points: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.damp_replucks, bool):
            raise ValueError("damp_replucks must be boolean")
        object.__setattr__(self, 'force_gains', _partial_gains(self.force_gains, name='force_gains'))
        object.__setattr__(self, 'force_gain_points',
                           _partial_gain_points(self.force_gain_points, name='force_gain_points'))
        if self.force_gains and self.model != 'modal':
            raise ValueError('force_gains requires model="modal"')
        if self.force_gain_points and self.model != 'modal':
            raise ValueError('force_gain_points requires model="modal"')
        if self.dispersion_fit not in ("legacy", "bracketed"):
            raise ValueError("dispersion_fit must be legacy or bracketed")
        if self.body_phase not in ("designed", "minimum"):
            raise ValueError("body_phase must be designed or minimum")
        if self.body_sampling not in ("native", "fixed"):
            raise ValueError("body_sampling must be native or fixed")
        if self.model == "coupled" and self.body_sampling != "native":
            raise ValueError('fixed body sampling requires model="waveguide" or "modal"')
        if self.model not in ("waveguide", "coupled", "modal"):
            raise ValueError("model must be waveguide, coupled or modal")
        if not np.isfinite(self.coupling) or self.coupling <= 0:
            raise ValueError("coupling must be finite and positive")
        if not np.isfinite(self.radiation) or not 0 <= self.radiation <= 1:
            raise ValueError("radiation must be between 0 and 1")
        if self.excitation not in ("velocity", "displacement"):
            raise ValueError("excitation must be velocity or displacement")
        if self.model == "modal":
            for name in ("sustain", "treble_decay", "body_size", "release"):
                if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                    raise ValueError(f"{name} must be finite and positive")
            for name in ("stiffness", "polarization", "prompt_decay", "diffuse", "pick_noise", "level",
                         "body", "brightness", "course_lag", "octave_level"):
                if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                    raise ValueError(f"{name} must be finite and nonnegative")
            if not np.isfinite(self.velocity_brightness) or not 0 <= self.velocity_brightness <= 1:
                raise ValueError("velocity_brightness must be between 0 and 1")
            if not np.isfinite(self.course_detune):
                raise ValueError("course_detune must be finite")

    def choke_group_for(self, pitch, params):
        return _string_group(params.get("string")) if self.damp_replucks else None

    def release_time(self) -> float:
        tail = _FIXED_BODY_TAIL if self.body_sampling == "fixed" else _BODY_TAIL
        return self.release+tail if self.model == "modal" else self.release

    def inserts(self) -> tuple[Effect, ...]:
        if self.model in ("coupled", "modal"):
            return ()  # Body radiation is already part of each voice.
        return (Filter(kind="highpass", cutoff=60.0),
                Body(size=self.body_size, diffuse=self.diffuse, mix=self.body, phase=self.body_phase,
                     sampling=self.body_sampling))

    def _string(self, freq: float, n: int, sr: int, hardness: float, curve, rng: np.random.Generator,
                pick: float | None = None, length_scale: float = 1.0, interpolation: str = "linear") -> np.ndarray:
        def render(m: int) -> np.ndarray:
            if self.model == "coupled":
                from notes.engine.coupled_string import coupled_string

                options = dict(pick=self.pick_position if pick is None else pick,
                               hardness=float(np.clip(hardness, 0, 1)), sustain=self.sustain,
                               treble_decay=self.treble_decay, stiffness=self.stiffness,
                               body_size=self.body_size, diffuse=self.diffuse, coupling=self.coupling,
                               radiation=self.radiation, length=.65 * length_scale)
                if self.prompt_decay > 0:
                    options["sustain"] = self.sustain * min(self.prompt_decay, 1.)
                primary = coupled_string(freq, m, sr, **options)
                if self.polarization > 0:
                    options.update(sustain=self.sustain * (1.4 if self.prompt_decay <= 0 else 1.),
                                   coupling=self.coupling * .2)
                    primary += self.polarization * coupled_string(freq * 2 ** (.7 / 1200), m, sr, **options)
                # Bridge velocity has physical-scale units; map it to the same
                # audio level range as the original string, using a fixed gain.
                return primary * 1000.
            return steel_string(freq, m, sr, rng, t60=_t60(self.sustain, freq), t60_high=self.treble_decay,
                                pick=self.pick_position if pick is None else pick, hardness=hardness,
                                stiffness=self.stiffness,
                                second=self.polarization, excitation=self.excitation,
                                dispersion_fit=self.dispersion_fit,
                                prompt_t60=(self.prompt_decay * _t60(self.sustain, freq)
                                            if self.prompt_decay > 0 else None))

        return render(n) if curve is None else variable_rate_read(render, curve, interpolation=interpolation)

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        if self.model == "modal":
            from notes.engine.modal_acoustic import modal_acoustic_voice

            return modal_acoustic_voice(self, v, ctx, rng)
        if 'force_gains' in v.params and _partial_gains(v.params['force_gains'], name='force_gains'):
            raise ValueError('force_gains requires model="modal"')
        if ('force_gain_points' in v.params
                and _partial_gain_points(v.params['force_gain_points'], name='force_gain_points')):
            raise ValueError('force_gain_points requires model="modal"')
        sr = ctx.sr
        legato = bool(v.params.get("legato", False))
        gate = ctx.samples(v.dur)
        n = gate + ctx.samples(self.release)
        position = float(v.params.get("pick_position", self.pick_position))
        hardness = float(v.params.get("pick_hardness", self.brightness))
        if "pick_position" in v.params and (not np.isfinite(position) or not 0 < position < 1):
            raise ValueError("per-note pick_position must be finite and between 0 and 1")
        if "pick_hardness" in v.params and (not np.isfinite(hardness) or not 0 <= hardness <= 1):
            raise ValueError("per-note pick_hardness must be finite and between 0 and 1")
        hardness *= _LEGATO_SOFTNESS if legato else 1.0
        hardness *= 1.0 - self.velocity_brightness * (1.0 - v.vel)
        curve = pitch_curve(v.params, n, sr, vibrato_shape="push", rng=rng)
        pick = position
        scale = 1.0
        if self.fretting:
            string = v.params.get("string")
            if string is not None:
                if not isinstance(string, int) or not 1 <= string <= 6:
                    raise ValueError("string must be an integer from 1 to 6")
                opened = _STANDARD_TUNING[6-string]
                scale = 2 ** (-float(np.clip(v.pitch-opened, 0, 24))/12)
            else:
                scale = fret_scale(v.pitch)
            pick = _along(position, scale)
        interpolation = v.params.get("pitch_interpolation", "linear")
        y = self._string(v.freq, n, sr, hardness, curve, rng, pick, scale, interpolation)
        if self.twelve:
            string = v.params.get("string")
            octave = string in _OCTAVE_COURSES if string is not None else v.pitch < _LOWEST_UNISON
            partner = self._string(v.freq * (2.0 if octave else 1.0) * 2.0 ** (self.course_detune / 1200.0), n, sr,
                                   hardness, curve, rng, pick, scale, interpolation)
            lag = int(round(self.course_lag * sr))
            # the octave string is the thin one, met first on a down stroke; a unison pair is alike
            y = delay(y, lag) + self.octave_level * partner if octave else y + self.octave_level * delay(partner, lag)
        if not legato:
            y = y + self.pick_noise * _pick_click(n, sr, rng) * float(np.max(np.abs(y)))
        return self.level * vel_gain(v.vel) * y * _gate(gate, n, sr, self.release)


@register_instrument("nylon_guitar")
@dataclass(frozen=True, kw_only=True)
class NylonGuitar(AcousticGuitar):
    """Experimental classical-guitar variant with displacement-like string readout.

    Uses the same mathematical waveguide and body, with softer excitation and
    lower stiffness. Fretting follows a fixed pick location along each string.
    """

    program: int | None = 24
    excitation: str = "displacement"
    fretting: bool = True
    stiffness: float = 1e-5
    brightness: float = 0.5
    treble_decay: float = 1.5
    pick_noise: float = 0.04
