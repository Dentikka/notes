"""Plucked strings: Karplus–Strong for the plain `Pluck`, a steel-string waveguide for the
electric guitar."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from notes.engine.articulation import _partial_gains, _string_group, pitch_curve, variable_rate_read
from notes.engine.base import Effect, Instrument, RenderContext, Voice
from notes.engine.bass import STYLES, contact_tone, excitation, length_ratio, technique
from notes.engine.bass import attack as bass_attack
from notes.engine.bass_profile import apply_profile, validate_profile, validate_string_voicing
from notes.engine.dsp import adsr, delay, filt, karplus_strong, vel_gain
from notes.engine.effects.pedal import PedalDrive
from notes.engine.effects.spectral_guide import SpectralGuide
from notes.engine.effects.tone import EQ, Cabinet, Drive, Filter, GuitarAmp
from notes.engine.effects.two_stage import TwoStageDrive
from notes.engine.open_strings import validate_sympathetic
from notes.engine.registry import build_effect, register_instrument
from notes.engine.string_model import steel_string
from notes.engine.waveguide_modes import decay_scales, pitch_offsets

__all__ = ["BassGuitar", "ElectricGuitar", "Pluck"]

#: Where each pickup senses the string (fraction of its length from the bridge).
_PICKUP_POSITION = {"bridge": 0.09, "middle": 0.17, "neck": 0.27}
#: Resonance of the pickup's inductance with the cable capacitance: (Hz, Q).
_PICKUP_RESONANCE = {"bridge": (4000.0, 1.4), "middle": (3600.0, 1.3), "neck": (3000.0, 1.2)}
#: Open strings of a guitar in standard tuning (MIDI), low to high.
_STANDARD_TUNING = (40, 45, 50, 55, 59, 64)
_MAX_FRET = 24
#: A note sounded by the fretting hand: its excitation is this much softer and quieter.
_LEGATO_SOFTNESS = 0.6
_LEGATO_LEVEL = 0.7
#: Time constant (s) of the pitch falling back after a pluck stretches the string.
_TENSION_TAU = 0.1
#: Strings 4-6 (D, A, low E) are wound on a standard electric set; G and up are plain. A note
#: without a string is taken as wound below G3, where only those strings reach.
_WOUND_STRINGS, _LOWEST_PLAIN = (4, 5, 6), 55


def _t60(sustain: float, freq: float) -> float:
    """Lower strings ring longer: T60 scales mildly with pitch around A3."""
    return sustain * (220.0 / freq) ** 0.3


def _bounded_control(name, value, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be in [0, {maximum}]")
    return value


def _bass_pickup_position(value: object) -> float:
    """Effective sensing point, as a fraction of vibrating length from the bridge."""
    try:
        position = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError('pickup_position must be finite in [0.01, 0.5]') from error
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(position) or not .01 <= position <= .5:
        raise ValueError('pickup_position must be finite in [0.01, 0.5]')
    return position


def _gate(gate: int, n: int, sr: int, release: float) -> np.ndarray:
    """Unity while the note is held, then a smooth damping to zero over `release` seconds."""
    return adsr(gate, n, sr, 0.001, 1.0, 1.0, release)


def _pick_click(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """The pick striking and slipping off the string: ~5 ms of broadband noise, 0.7–9 kHz,
    with a 0.3 ms rise and a 1.5 ms decay, peak-normalised (so `pick_noise` 1 matches the
    string's own peak)."""
    k = min(n, int(0.006 * sr))
    click = np.zeros(n)
    if k < 2:
        return click
    t = np.arange(k) / sr
    burst = filt(filt(rng.uniform(-1.0, 1.0, k), "highpass", 700.0, sr, 0.7), "lowpass", 9000.0, sr, 0.7)
    burst *= (1.0 - np.exp(-t / 0.0003)) * np.exp(-t / 0.0015)
    click[:k] = burst / max(float(np.max(np.abs(burst))), 1e-9)
    return click


def fret_scale(pitch: float, string: int | None = None) -> float:
    """How much shorter than the open string the vibrating length is for this note.

    With an explicit string (1=high e, 6=low E), use that string's fret. Otherwise
    use the highest string that can play the note (lowest fret). The pick and the pickups
    sit at fixed distances from the bridge, so
    as a fretted string gets shorter they sit relatively further along it: at the 12th
    fret the neck pickup is near the middle of the string, which is why high notes on the
    neck pickup sound round and hollow.
    """
    if string is None:
        open_string = max((s for s in _STANDARD_TUNING if s <= pitch), default=_STANDARD_TUNING[0])
    else:
        if not isinstance(string, int) or not 1 <= string <= 6:
            raise ValueError("string must be an integer from 1 to 6")
        open_string = _STANDARD_TUNING[6-string]
    fret = float(np.clip(pitch - open_string, 0.0, _MAX_FRET))
    return 2.0 ** (-fret / 12.0)


def _along(position: float, scale: float) -> float:
    """A point `position` (fraction of the open string) as a fraction of a string `scale`
    as long, folded into (0, 0.5]: a comb at p is the same as at 1 - p."""
    p = min(position / scale, 0.99)
    return float(np.clip(min(p, 1.0 - p), 0.01, 0.5))


def _finger_drift(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """A slow, smooth random wander of unit peak: the fretting finger's pressure."""
    t = np.arange(n) / sr
    wander = sum(np.sin(2.0 * np.pi * f * t + rng.uniform(0.0, 2.0 * np.pi)) / k
                 for k, f in enumerate((0.6, 1.7, 3.1), start=1))
    return wander / (1.0 + 1.0 / 2 + 1.0 / 3)


def _string(v: Voice, n: int, sr: int, render_at_fixed_pitch) -> np.ndarray:
    """Render n samples, following the note's vibrato, bend or slide if it has one."""
    curve = pitch_curve(v.params, n, sr)
    return render_at_fixed_pitch(n) if curve is None else variable_rate_read(
        render_at_fixed_pitch, curve, interpolation=v.params.get("pitch_interpolation", "linear"))


def _note_stiffness(v: Voice, fallback: float) -> float:
    if "stiffness" not in v.params:
        return fallback
    value = float(v.params["stiffness"])
    if not np.isfinite(value) or value < 0:
        raise ValueError("per-note stiffness must be finite and nonnegative")
    return value


def _excitation_noise(value: object) -> float:
    try:
        noise = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError('excitation_noise must be finite in [0,1]') from error
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(noise) or not 0 <= noise <= 1:
        raise ValueError('excitation_noise must be finite in [0,1]')
    return noise


@register_instrument("pluck")
@dataclass(frozen=True, kw_only=True)
class Pluck(Instrument):
    """A bare plucked string with a hint of wooden body — harp, koto, nylon-ish.

    `sustain` is T60 in seconds at A3, `brightness` the pluck's spectral tilt, `pick` the
    pluck position along the string (0.5 = middle: soft, hollow).
    """

    program: int | None = 24
    sustain: float = 3.0
    brightness: float = 0.5
    pick: float = 0.2
    body: float = 0.5
    release: float = 0.08
    level: float = 0.84

    def release_time(self) -> float:
        return self.release

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        gate = ctx.samples(v.dur)
        n = gate + ctx.samples(self.release)
        t60 = _t60(self.sustain, v.freq)
        y = _string(v, n, ctx.sr, lambda m: karplus_strong(
            v.freq, m, ctx.sr, rng, t60=t60, brightness=self.brightness, pick=self.pick))
        if self.body:
            y = filt(y, "peak", 190.0, ctx.sr, 1.2, 6.0 * self.body)
        return self.level * vel_gain(v.vel) * y * _gate(gate, n, ctx.sr, self.release)


@register_instrument("electric_guitar")
@dataclass(frozen=True, kw_only=True)
class ElectricGuitar(Instrument):
    """Steel strings (`notes.engine.string_model`) through a magnetic pickup into a modelled
    amp and cabinet.

    `drive` 0 is clean and 1 heavy distortion; `tone` darkens (0) or brightens (1) the amp and
    cabinet; `cabinet` is the `Cabinet` model ('greenback', the smoother 'filters' or the
    close-miked 'combo'); `pickup` is 'neck', 'middle' or 'bridge'; `pick_noise`
    is the level of the pick's click. The string: `sustain` is the T60 (s) of the fundamental
    at A3 (longer below, shorter above), `treble_decay` the T60 of partials near 4 kHz,
    `brightness` the hardness of the pick, `pick_position` where it strikes (fraction of the
    string from the bridge), `stiffness` the inharmonicity B, `polarization` the level of
    the string's second, slightly detuned vibration (with `prompt_decay` > 0, the long
    "aftersound" that remains once the picked vibration, ringing `prompt_decay` x the
    sustain, has died: the two-stage decay of a pluck), `pitch_attack` how many cents sharp
    a full-velocity pluck starts (tension falling back over ~0.1 s), `pitch_drift` the
    cents a fretting finger lets the pitch wander, `velocity_brightness` how much softer
    picking also rounds the pluck (0: velocity sets only the level; 1: a note at velocity
    0.3 is picked with 0.3 x the hardness, as a gently picked string sounds darker);
    `wound_treble` and `wound_brightness` scale the treble decay and the pluck's hardness on
    the wound strings (D, A, low E), which lose their highs faster than the plain ones (1:
    every string alike). With `fretting`, each note is placed on a string and fret
    (`fret_scale`) and the pick and pickup positions are taken along the shortened string;
    otherwise they are the same fractions for every note.

    ``amplified=False`` bypasses the amp and cabinet for a direct pickup signal.
    A PedalDrive or TwoStageDrive in ``drive_stage`` replaces the stock GuitarAmp,
    operating on the summed pickup output before the cabinet. In this mode
    the pedal supplies its own gain and tone controls. The instrument's
    tone still controls the cabinet and amplified=False bypasses both stages.
    ``pickup_guide`` optionally shapes the summed pickup signal using a silent
    direct SpectralBank before the shared nonlinear amplifier. Track effects
    still operate after the cabinet. With ``damp_replucks=True`` a later note
    on the same explicit string stops its predecessor with a 5 ms fade.
    Unassigned strings keep ringing, including in the spectral guide.
    Set ``guide_muted=False`` to keep palm-muted notes out of the pickup
    correction. They rejoin the other strings before the amplifier.

    Optional ``pickup_position``, ``pickup_width`` and ``coil_spacing`` enable a
    spatial pickup with fractional delays and a uniform sensing aperture. These
    lengths are fractions of the open string when fretting=True, otherwise of
    the vibrating string. Spacing selects two equal in-phase coils. The whole
    aperture must lie inside the vibrating string. Fundamental gain is normalized.
    ``pickup_cutoff`` and ``pickup_q`` override the electrical lowpass independently.
    Default None/zero values preserve the original point pickup and its filter.

    Per-note ``pick_position`` and ``pick_hardness`` override the constructor
    controls before fret geometry and mute/legato/velocity modifiers.
    Per-note ``stiffness`` overrides the dispersion B directly for the vibrating
    length; it is not additionally scaled by the fret geometry.
    ``stiffness_reference="open"`` instead interprets the constructor's B at
    the open-string length and divides it by the squared fret length ratio.
    It requires fretting=True; per-note B still overrides it absolutely.
    The default "vibrating" retains the original fixed B. This is a fixed-tension
    geometric approximation, not a model of changing tension during bends.
    Use the existing bracketed dispersion fit to avoid the legacy search fallback.
    ``dispersion_fit="bracketed"`` avoids silently disabling stiffness when a
    trial resonance lies outside the old narrow search. Default "legacy" retains
    the original waveform; both use the same two-allpass dispersion model.

    ``excitation_gains`` controls generated excitation-period DFT bins before
    the feedback loop; it accepts note overrides and an empty reset. These are
    not exact resonant-partial gains. ``excitation_noise`` controls initial
    spatial noise in 0..1, independently of the short ``pick_noise`` click.
    Defaults preserve the previous spectrum, noise draws and waveform exactly.
    ``pluck_sampling="spectral"`` uses a continuous pick coordinate instead of
    rounding it to a sample; "grid" preserves the original period construction.
    ``partial_t60_scales`` multiplies individual waveguide modes' T60s without
    changing their frequencies or mathematical state after the generated
    excitation period. The source period itself is retained. Both
    polarisations retain their lifetime ratio; empty/unity settings preserve
    old signals exactly. Values refer to source time before pitch readout/release.
    ``partial_pitch_cents`` optionally retunes modes by up to +/-100 cents after
    initialization, preserving generated states and native lifetimes. Empty/zero
    offsets preserve the old path; mode crossings and Nyquist violations fail.

    Per-note parameters: ``palm_mute=True`` for chugs that ring `mute_decay` seconds (T60)
    with the pluck softened to `mute_brightness`. Per-note ``mute_decay`` (positive
    seconds) and ``mute_brightness`` (0..1) override those controls and require
    ``palm_mute=True``; they prescribe losses/excitation, not a physical palm contact.
    ``mute_loss_tilt`` (0..0.95) moves part of the broadband loop loss to
    frequency-dependent damping, preserving loss per cycle at the fundamental.
    ``mute_rise`` (0..0.1 seconds) softens the front of the muted stroke,
    including its click, without moving the note. Both accept per-note overrides.
    ``mute_reference_pitch`` sets the lowest MIDI pitch calibrated with
    mute_decay. Below this anchor the fundamental T60 alone grows inversely
    with frequency, up to twice its value at one octave down. This optional
    extrapolation leaves higher modes alone. An explicit first entry in
    partial_t60_scales takes priority.
    ``legato=True`` for a note sounded by the
    fretting hand (hammer-on, pull-off, the end of a slide): no pick click, a softer and
    quieter start, no pitch kick; ``string=1..6`` (high e to low E) for which string a note
    is on, otherwise wound below G3; and ``vibrato``, ``bend``, ``slide`` (see
    `notes.engine.articulation`; vibrato is pushed across the fret, only ever sharpening).
    """

    drive: float = 0.5
    tone: float = 0.5
    cabinet: str = "greenback"
    amplified: bool = True
    drive_stage: PedalDrive | TwoStageDrive | Mapping[str, Any] | None = None
    pickup_guide: SpectralGuide | Mapping[str, Any] | None = None
    guide_muted: bool = True
    damp_replucks: bool = False
    pickup: str = "bridge"
    pickup_position: float | None = None
    pickup_width: float = 0.0
    coil_spacing: float = 0.0
    pickup_cutoff: float | None = None
    pickup_q: float | None = None
    sustain: float = 9.0
    treble_decay: float = 2.5
    brightness: float = 0.7
    pick_position: float = 0.15
    stiffness: float = 4e-5
    stiffness_reference: str = "vibrating"
    dispersion_fit: str = "legacy"
    polarization: float = 0.3
    prompt_decay: float = 0.0
    pitch_attack: float = 8.0
    pitch_drift: float = 0.0
    fretting: bool = False
    pick_noise: float = 0.2
    excitation_gains: tuple[float, ...] = ()
    excitation_noise: float = .1
    pluck_sampling: str = "grid"
    partial_t60_scales: tuple[float, ...] = ()
    partial_pitch_cents: tuple[float, ...] = ()
    velocity_brightness: float = 0.0
    wound_treble: float = 1.0
    wound_brightness: float = 1.0
    mute_decay: float = 0.5
    mute_brightness: float = 0.75
    mute_loss_tilt: float = 0.
    mute_rise: float = 0.
    mute_reference_pitch: float | None = None
    release: float = 0.06
    level: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.damp_replucks, bool):
            raise ValueError("damp_replucks must be boolean")
        if isinstance(self.drive_stage, Mapping):
            if self.drive_stage.get("type") not in ("pedal_drive", "two_stage_drive"):
                raise ValueError("drive_stage needs a pedal_drive spec or two_stage_drive spec")
            object.__setattr__(self, "drive_stage", build_effect(self.drive_stage))
        if self.drive_stage is not None and not isinstance(self.drive_stage, (PedalDrive, TwoStageDrive)):
            raise ValueError("drive_stage needs a PedalDrive or TwoStageDrive")
        if not isinstance(self.guide_muted, bool):
            raise ValueError("guide_muted must be boolean")
        _bounded_control("mute_loss_tilt", self.mute_loss_tilt, .95)
        _bounded_control("mute_rise", self.mute_rise, .1)
        if self.mute_reference_pitch is not None:
            _bounded_control("mute_reference_pitch", self.mute_reference_pitch, 127.)
        if isinstance(self.pickup_guide, Mapping):
            if self.pickup_guide.get("type") != "spectral_guide":
                raise ValueError("pickup_guide needs a spectral_guide spec")
            object.__setattr__(self, "pickup_guide", build_effect(self.pickup_guide))
        if self.pickup_guide is not None and not isinstance(self.pickup_guide, SpectralGuide):
            raise ValueError("pickup_guide needs a SpectralGuide")
        object.__setattr__(self, 'excitation_gains', _partial_gains(self.excitation_gains, name='excitation_gains'))
        object.__setattr__(self, 'excitation_noise', _excitation_noise(self.excitation_noise))
        object.__setattr__(self, 'partial_t60_scales', decay_scales(self.partial_t60_scales))
        object.__setattr__(self, 'partial_pitch_cents', pitch_offsets(self.partial_pitch_cents))
        if self.pluck_sampling not in ("grid", "spectral"):
            raise ValueError("pluck_sampling must be grid or spectral")
        if self.stiffness_reference not in ("vibrating", "open"):
            raise ValueError('stiffness_reference must be vibrating or open')
        if self.stiffness_reference == "open":
            if not self.fretting:
                raise ValueError('open stiffness_reference requires fretting=True')
            try:
                value = float(self.stiffness)
            except (TypeError, ValueError) as error:
                raise ValueError('open-string stiffness must be finite and nonnegative') from error
            if not np.isfinite(value) or value < 0:
                raise ValueError('open-string stiffness must be finite and nonnegative')
            object.__setattr__(self, 'stiffness', value)
        if self.dispersion_fit not in ("legacy", "bracketed"):
            raise ValueError("dispersion_fit must be legacy or bracketed")
        if self.pickup not in _PICKUP_POSITION:
            raise ValueError(f"pickup must be one of {', '.join(_PICKUP_POSITION)}, got {self.pickup!r}")
        position = _PICKUP_POSITION[self.pickup] if self.pickup_position is None else self.pickup_position
        if not np.isfinite(position) or not 0 < position < 1:
            raise ValueError("pickup_position must be finite and between 0 and 1")
        if (not np.isfinite(self.pickup_width) or self.pickup_width < 0
                or not np.isfinite(self.coil_spacing) or self.coil_spacing < 0):
            raise ValueError("pickup_width and coil_spacing must be finite and nonnegative")
        extent = (self.pickup_width+self.coil_spacing)/2
        if position-extent < 0 or position+extent > 1:
            raise ValueError("pickup aperture must lie inside the open string")
        for name in ("pickup_cutoff", "pickup_q"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")

    def release_time(self) -> float:
        return self.release

    def to_spec(self):
        spec = super().to_spec()
        if self.drive_stage is not None:
            spec["drive_stage"] = self.drive_stage.to_spec()
        if self.pickup_guide is not None:
            spec["pickup_guide"] = self.pickup_guide.to_spec()
        return spec

    def choke_group_for(self, pitch, params):
        return _string_group(params.get("string")) if self.damp_replucks else None

    def inserts(self) -> tuple[Effect, ...]:
        freq, q = _PICKUP_RESONANCE[self.pickup]
        freq = freq if self.pickup_cutoff is None else self.pickup_cutoff
        q = q if self.pickup_q is None else self.pickup_q
        direct = (Filter(kind="lowpass", cutoff=freq, q=q),)
        if self.pickup_guide is not None and self.pickup_guide.active:
            direct += (self.pickup_guide,)
        if not self.amplified:
            return direct
        return direct + (
            self.drive_stage if self.drive_stage is not None else GuitarAmp(drive=self.drive, tone=self.tone),
            Cabinet(tone=self.tone, model=self.cabinet),
        )

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        sr = ctx.sr
        gains = _partial_gains(v.params.get('excitation_gains', self.excitation_gains), name='excitation_gains')
        noise = _excitation_noise(v.params.get('excitation_noise', self.excitation_noise))
        losses = decay_scales(v.params.get('partial_t60_scales', self.partial_t60_scales))
        offsets = pitch_offsets(v.params.get('partial_pitch_cents', self.partial_pitch_cents))
        sampling = v.params.get('pluck_sampling', self.pluck_sampling)
        if sampling not in ("grid", "spectral"):
            raise ValueError("pluck_sampling must be grid or spectral")
        stiffness = _note_stiffness(v, self.stiffness)
        muted = bool(v.params.get("palm_mute", False))
        legato = bool(v.params.get("legato", False))
        if not muted and ("mute_loss_tilt" in v.params or "mute_rise" in v.params):
            raise ValueError("per-note mute_loss_tilt and mute_rise require palm_mute=True")
        tilt = _bounded_control("mute_loss_tilt", v.params.get("mute_loss_tilt", self.mute_loss_tilt), .95)
        rise = _bounded_control("mute_rise", v.params.get("mute_rise", self.mute_rise), .1)
        if muted and not losses and self.mute_reference_pitch is not None and v.pitch < self.mute_reference_pitch:
            losses = (2**min(1., (self.mute_reference_pitch-v.pitch)/12),)
        mute_decay, mute_brightness = self.mute_decay, self.mute_brightness
        for name in ("mute_decay", "mute_brightness"):
            if name not in v.params:
                continue
            if not muted:
                raise ValueError(f"per-note {name} requires palm_mute=True")
            value = float(v.params[name])
            if not np.isfinite(value) or (value <= 0 if name == "mute_decay" else not 0 <= value <= 1):
                bound = "positive" if name == "mute_decay" else "between 0 and 1"
                raise ValueError(f"per-note {name} must be finite and {bound}")
            if name == "mute_decay":
                mute_decay = value
            else:
                mute_brightness = value
        t60 = mute_decay if muted else _t60(self.sustain, v.freq)
        t60_high = min(self.treble_decay, 0.3 * t60) if muted else self.treble_decay
        pick_position = float(v.params.get("pick_position", self.pick_position))
        pick_hardness = float(v.params.get("pick_hardness", self.brightness))
        if "pick_position" in v.params and (not np.isfinite(pick_position) or not 0 < pick_position < 1):
            raise ValueError("per-note pick_position must be finite and between 0 and 1")
        if "pick_hardness" in v.params and (not np.isfinite(pick_hardness) or not 0 <= pick_hardness <= 1):
            raise ValueError("per-note pick_hardness must be finite and between 0 and 1")
        hardness = pick_hardness * (mute_brightness if muted else 1.0) * (_LEGATO_SOFTNESS if legato else 1.0)
        hardness *= 1.0 - self.velocity_brightness * (1.0 - v.vel)
        string = v.params.get("string")
        if (string in _WOUND_STRINGS) if string is not None else v.pitch < _LOWEST_PLAIN:
            t60_high *= self.wound_treble
            hardness *= self.wound_brightness
        scale = fret_scale(v.pitch, string) if self.fretting else 1.0
        if self.stiffness_reference == "open" and "stiffness" not in v.params:
            stiffness /= scale**2
        position = _along(_PICKUP_POSITION[self.pickup], scale)
        spatial = self.pickup_position is not None or self.pickup_width > 0 or self.coil_spacing > 0
        if spatial:
            position = (_PICKUP_POSITION[self.pickup] if self.pickup_position is None else self.pickup_position)/scale
        pick = _along(pick_position, scale)
        lag = int(round(position * sr / v.freq))

        def string(m: int) -> np.ndarray:
            prompt = self.prompt_decay * t60 if self.prompt_decay > 0 and not muted else None
            y = steel_string(v.freq, m, sr, rng, t60=t60, t60_high=t60_high, pick=pick,
                             hardness=hardness, stiffness=stiffness, second=self.polarization,
                             dispersion_fit=self.dispersion_fit,
                             prompt_t60=prompt, excitation_gains=gains, noise=noise, pluck_sampling=sampling,
                             partial_t60_scales=losses, partial_pitch_cents=offsets, loss_tilt=tilt if muted else 0.)
            if spatial:
                from notes.engine.pickup import spatial_pickup

                return spatial_pickup(y, v.freq, sr, position, self.pickup_width/scale, self.coil_spacing/scale)
            # The pickup senses the string at one point: a comb that shapes the harmonics.
            return (y - delay(y, lag)) / (2.0 * np.sin(np.pi * position)) if lag >= 1 else y

        gate = ctx.samples(v.dur)
        n = gate + ctx.samples(self.release)
        curve = pitch_curve(v.params, n, sr, vibrato_shape="push", rng=rng)
        if self.pitch_attack and not legato:
            glide = self.pitch_attack / 100.0 * v.vel * np.exp(-np.arange(n) / (_TENSION_TAU * sr))
            curve = glide if curve is None else curve + glide
        if self.pitch_drift:
            drift = _finger_drift(n, sr, rng) * self.pitch_drift / 100.0
            curve = drift if curve is None else curve + drift
        y = string(n) if curve is None else variable_rate_read(
            string, curve, interpolation=v.params.get("pitch_interpolation", "linear"))
        # A hammered or pulled note: quieter, and no pick to click.
        y = y * _LEGATO_LEVEL if legato else y + self.pick_noise * _pick_click(n, sr, rng)
        if muted and rise:
            length = min(n, ctx.samples(rise))
            y[:length] *= np.sin(np.arange(length)*np.pi/(2*rise*sr))**2
        return self.level * vel_gain(v.vel) * y * _gate(gate, n, sr, self.release)


@register_instrument("bass_guitar")
@dataclass(frozen=True, kw_only=True)
class BassGuitar(Instrument):
    """Electric bass: steel-string waveguide (`notes.engine.string_model`), played with the
    fingers, through a pickup straight into the desk (no cabinet).

    `sustain` is the T60 (s) of the fundamental at A3 (longer on the low strings),
    `treble_decay` the T60 near 4 kHz; `brightness` is the hardness of the attack (fingers
    ~0.4, pick ~0.8); `tone` sets the low-pass of the DI from dark (0) to growly (1); `drive`
    a little preamp saturation. `clank` is the level of the wound string slapping the frets
    on a pluck; `cabinet` sends it through a bass amp's speaker (low lift, a growl around
    800 Hz, nothing above ~4 kHz) instead of straight into the desk. Per-note
    ``palm_mute=True`` gives a muted thump, ``legato=True`` a note without the pitch kick
    and the clank of a pluck.
    ``dispersion_fit="bracketed"`` opts into the corrected stiffness search;
    "legacy" preserves the original waveform.
    Per-note ``stiffness`` overrides B for this note's vibrating string length.
    ``partial_t60_scales`` supplies optional positive waveguide modal lifetime
    multipliers, also per note. Empty retains the original source. These change
    losses, not the excitation controls or gate; realism requires separate checks.
    In legacy mode ``pickup_position`` sets the effective readout distance
    from the bridge as a fraction of this note's vibrating length, also per
    note. The default 0.2 preserves the original readout.
    ``secondary_t60_scales`` overrides the first N modal lifetime factors for
    the second vibration alone. Remaining factors inherit partial_t60_scales.
    Optional technique selects finger, pick, mute, thumb slap ("thumb") or
    pulled string ("pop"). Use BassGuitar.articulated() for a matching pickup
    and longer sustain. The original source remains available as "legacy".
    A note can change technique without changing its pitch or velocity.
    In articulated modes pick_position is the nominal finger distance from
    the bridge. Pickup, plucking distance and contact width are specified
    relative to the open string and follow fretting.
    Per-note pick_position directly sets the contact point as a fraction of
    the open string, overriding the technique's usual location. Per-note
    clank scales the collision independently of string excitation.
    Explicit string=1..4 corresponds to G,D,A,E. Without an assignment the
    lowest fret is used. palm_mute selects mute and legato omits impacts.
    damp_replucks fades the previous sound on the same assigned string.
    BassGuitar.studio() selects a modal string and delayed fret impacts.
    In Studio, strike_model='travel' launches a pair of wavefronts and
    ties the collision to the string and fret. Legato bypasses the launch.
    palm_response (0..1) adjusts the late fundamental loss on muted
    studio notes by string and fret. It leaves the first 100 ms intact.
    The waveguide remains the default. A legacy note always uses it.
    In a track, sympathetic (0..3) excites idle strings via the bridge.
    Use damp_strings=(4, 3) on a note to stop the low E and A as well.
    """

    program: int | None = 33
    sustain: float = 5.0
    partial_t60_scales: tuple[float, ...] = ()
    treble_decay: float = 0.1
    brightness: float = 0.4
    pick_position: float = 0.22
    stiffness: float = 5e-5
    dispersion_fit: str = "legacy"
    polarization: float = 0.2
    pitch_attack: float = 15.0
    pickup_position: float = 0.2
    secondary_t60_scales: tuple[float, ...] = ()
    tone: float = 0.5
    drive: float = 0.1
    clank: float = 0.3
    technique: str = 'legacy'
    damp_replucks: bool = False
    cabinet: bool = False
    release: float = 0.08
    level: float = 0.19
    sympathetic: float = 0.
    bass_model: str = 'waveguide'
    bass_profile: tuple[tuple[float, ...], ...] = ()
    strike_model: str = 'fixed'
    palm_response: float = 0.
    palm_attack: float = 0.
    open_stiffness: tuple[float, ...] = ()
    fret_losses: tuple[tuple[float, ...], ...] = ()
    string_voicing: tuple = ()
    stop_response: float = 0.

    @classmethod
    def studio(cls, **overrides):
        """A dual-pickup bass with two vibration planes and per-technique losses.

        open_stiffness specifies four open-length coefficients in G, D, A, E
        order. Per-note stiffness still sets the vibrating-length value.
        string_voicing rows give technique, string (1=G) and ten harmonic
        offsets in dB, added to bass_profile before power normalization.
        fret_losses rows give string, fret and extra dB/s for H1 to H8.
        Muted notes bypass these corrections.
        palm_attack (0..1) adjusts the first 295 ms of muted travel
        strokes according to the played string. Legato bypasses it.
        stop_response (0..1) blends in a technique-specific stop after
        note-off, with a tail up to 2.5 times release. Mutes keep the
        original gate. A new strike on the same string still chokes it.
        """
        return cls.articulated(**{'bass_model': 'studio', 'drive': 0., 'pitch_attack': 7., **overrides})

    @classmethod
    def roundwound(cls, **overrides):
        """Bright low-action setup. Velocity controls fret buzz and note decay."""
        return cls.studio(**{'bass_model': 'roundwound', 'technique': 'pick', 'tone': 1., **overrides})

    @classmethod
    def articulated(cls, **overrides):
        """A four-string DI bass set up for mixed right-hand techniques."""
        options = dict(technique='finger', damp_replucks=True, pickup_position=.115,
                       pick_position=.115, sustain=10.5, treble_decay=.36, brightness=.5,
                       tone=.85, drive=.035, dispersion_fit='bracketed')
        return cls(**{**options, **overrides})

    def __post_init__(self) -> None:
        technique(self.technique)
        validate_sympathetic(self)
        if self.bass_model not in ('waveguide', 'studio', 'roundwound'):
            raise ValueError('bass_model must be waveguide, studio or roundwound')
        _bounded_control('stop_response', self.stop_response, 1.)
        if self.stop_response and self.bass_model != 'studio':
            raise ValueError('stop_response requires studio bass')
        if self.strike_model not in ('fixed', 'travel'):
            raise ValueError('strike_model must be fixed or travel')
        if self.strike_model == 'travel' and self.bass_model != 'studio':
            raise ValueError('strike_model=travel requires the studio bass')
        if (isinstance(self.palm_response, (bool, np.bool_)) or
                not isinstance(self.palm_response, (int, float, np.integer, np.floating)) or
                not 0 <= self.palm_response <= 1):
            raise ValueError('palm_response must be finite in [0,1]')
        if self.palm_response and self.bass_model != 'studio':
            raise ValueError('palm_response requires the studio bass')
        object.__setattr__(self, 'palm_response', float(self.palm_response))
        object.__setattr__(self, 'palm_attack', _bounded_control('palm_attack', self.palm_attack, 1.))
        if self.palm_attack and self.strike_model != 'travel':
            raise ValueError('palm_attack requires strike_model=travel')
        if not isinstance(self.open_stiffness, (list, tuple)) or len(self.open_stiffness) not in (0, 4):
            raise ValueError('open_stiffness requires four coefficients')
        if self.open_stiffness and self.bass_model == 'waveguide':
            raise ValueError('open_stiffness requires studio or roundwound bass')
        values = tuple(_bounded_control('open_stiffness', b, .001) for b in self.open_stiffness)
        object.__setattr__(self, 'open_stiffness', values)
        if not isinstance(self.fret_losses, (list, tuple)):
            raise ValueError('fret_losses must be a sequence')
        table = {}
        for row in self.fret_losses:
            if not isinstance(row, (list, tuple)) or len(row) != 10:
                raise ValueError('fret_losses requires a string, fret and eight rates')
            wire, fret, *rates = row
            if (type(wire) is not int or not 1 <= wire <= 4 or type(fret) is not int
                    or not 0 <= fret <= 24 or (wire, fret) in table):
                raise ValueError('fret_losses requires distinct strings 1..4 and frets 0..24')
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not -5 <= x <= 6 for x in rates):
                raise ValueError('fret_losses rates must lie in [-5,6] dB/s')
            table[wire, fret] = (wire, fret, *map(float, rates))
        if table and self.bass_model == 'waveguide':
            raise ValueError('fret_losses requires studio or roundwound bass')
        object.__setattr__(self, 'fret_losses', tuple(table.values()))
        object.__setattr__(self, 'bass_profile', validate_profile(self.bass_profile))
        object.__setattr__(self, 'string_voicing', validate_string_voicing(self.string_voicing))
        if self.string_voicing and self.bass_model != 'studio':
            raise ValueError('string_voicing requires bass_model=studio')
        if self.bass_profile and self.bass_model != 'studio':
            raise ValueError('bass_profile requires bass_model=studio')
        if self.bass_model != 'waveguide':
            for name in ('sustain', 'treble_decay'):
                value = getattr(self, name)
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f'{name} must be finite and positive')
        if not isinstance(self.damp_replucks, bool):
            raise ValueError('damp_replucks must be boolean')
        object.__setattr__(self, 'partial_t60_scales', decay_scales(self.partial_t60_scales))
        object.__setattr__(self, 'pickup_position', _bass_pickup_position(self.pickup_position))
        object.__setattr__(self, 'secondary_t60_scales', decay_scales(self.secondary_t60_scales))
        if self.dispersion_fit not in ("legacy", "bracketed"):
            raise ValueError("dispersion_fit must be legacy or bracketed")

    def release_time(self) -> float:
        return self.release * (2.5 if self.stop_response else 1.)

    def to_spec(self):
        spec = super().to_spec()
        if self.bass_model == 'waveguide':
            spec.pop('bass_model')
        if not self.stop_response:
            spec.pop('stop_response')
        if not self.bass_profile:
            spec.pop('bass_profile')
        if not self.string_voicing:
            spec.pop('string_voicing')
        if self.strike_model == 'fixed':
            spec.pop('strike_model')
        if not self.palm_response:
            spec.pop('palm_response')
        if not self.palm_attack:
            spec.pop('palm_attack')
        if not self.open_stiffness:
            spec.pop('open_stiffness')
        if not self.fret_losses:
            spec.pop('fret_losses')
        if not self.sympathetic:
            spec.pop('sympathetic')
        return spec

    def choke_group_for(self, pitch, params):
        string = params.get("string")
        if not self.damp_replucks or string is None:
            return None
        if type(string) is not int or not 1 <= string <= 4:
            raise ValueError('bass string must be an integer from 1 to 4, G to E')
        return f'bass-{string}'

    def inserts(self) -> tuple[Effect, ...]:
        chain: tuple[Effect, ...] = (Filter(kind="lowpass", cutoff=900.0 + 3000.0 * self.tone, q=0.8),)
        if self.drive > 0:
            chain += (Drive(amount=self.drive, tone=2500.0 + 3000.0 * self.tone),)
        if self.cabinet:
            chain += (
                Filter(kind="highpass", cutoff=38.0, q=0.7),
                EQ(low=2.0, low_freq=100.0, mid=3.0, mid_freq=800.0, mid_q=0.8),
                Filter(kind="lowpass", cutoff=4000.0, q=0.7),
            )
        return chain

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        sr = ctx.sr
        stiffness = _note_stiffness(v, self.stiffness)
        losses = decay_scales(v.params.get('partial_t60_scales', self.partial_t60_scales))
        muted = bool(v.params.get("palm_mute", False))
        legato = bool(v.params.get("legato", False))
        t60 = 0.4 if muted else _t60(self.sustain, v.freq)
        position = _bass_pickup_position(v.params.get('pickup_position', self.pickup_position))
        secondary = decay_scales(v.params.get('secondary_t60_scales', self.secondary_t60_scales))
        mode = technique(v.params.get('technique', self.technique))
        if muted and mode != 'legacy':
            mode = 'mute'
        style = STYLES.get(mode)
        studio = style is not None and self.bass_model != 'waveguide'
        if not style and 'pick_position' in v.params:
            raise ValueError('per-note bass pick_position requires an articulated technique')
        clank = self.clank
        if 'clank' in v.params:
            clank = _bounded_control('clank', v.params['clank'], 2.)
        if style:
            ratio = length_ratio(v.pitch, v.params.get('string'))
            if not np.isfinite(self.pick_position) or not 0 < self.pick_position < 1:
                raise ValueError('articulated bass pick_position must be in (0, 1)')
            contact = self.pick_position*style.position
            if 'pick_position' in v.params:
                contact = _bounded_control('pick_position', v.params['pick_position'], 1.)
                if not 0 < contact < ratio:
                    raise ValueError('pick_position must lie inside the vibrating string')
            if 'stiffness' not in v.params:
                stiffness /= ratio**2
            if mode == 'mute' or muted:
                t60 = .44*_t60(self.sustain, v.freq)
        lag = int(round(position * sr / v.freq))

        def string(m: int) -> np.ndarray:
            if studio:
                from notes.engine.bass_motion import collision, motion

                wave = motion(m, sr, rng, self, v, mode, ratio, stiffness, position, contact, losses, secondary)
                if self.strike_model == 'travel' and not legato:
                    collision(wave, sr, rng, v, mode, clank, ratio=ratio)
                return wave
            if style:
                from notes.engine.pickup import spatial_pickup

                y = steel_string(v.freq, m, sr, rng, t60=t60, t60_high=min(self.treble_decay*style.treble, t60),
                                 pick=_along(contact, ratio),
                                 hardness=self.brightness*style.hardness, noise=.026,
                                 stiffness=stiffness, second=self.polarization, dispersion_fit=self.dispersion_fit,
                                 partial_t60_scales=losses, secondary_t60_scales=secondary,
                                 excitation_gains=excitation(style, ratio),
                                 contact_width=style.width/ratio, contact_edge=style.edge,
                                 loss_tilt=.17 if style is STYLES['mute'] else 0., pluck_sampling='spectral')
                center = _along(position, ratio)
                return spatial_pickup(y, v.freq, sr, center, min(.018/ratio, center*.35),
                                      min(.094/ratio, center*1.35))
            y = steel_string(v.freq, m, sr, rng, t60=t60, t60_high=min(self.treble_decay, t60),
                             pick=self.pick_position, hardness=self.brightness * (0.7 if muted else 1.0),
                             noise=0.05, stiffness=stiffness, second=self.polarization,
                             dispersion_fit=self.dispersion_fit, partial_t60_scales=losses,
                             secondary_t60_scales=secondary)
            return (y - delay(y, lag)) / (2.0 * np.sin(np.pi * position)) if lag >= 1 else y

        gate = ctx.samples(v.dur)
        stop = self.stop_response if studio and mode != 'mute' and self.release > 0 else 0.
        n = gate + ctx.samples(self.release_time() if stop else self.release)
        curve = pitch_curve(v.params, n, sr, vibrato_shape="push", rng=rng)
        if self.pitch_attack and not legato:
            glide = self.pitch_attack / 100.0 * v.vel * np.exp(-np.arange(n) / (_TENSION_TAU * sr))
            if style:
                glide *= style.pitch
            curve = glide if curve is None else curve + glide
        y = string(n) if curve is None else variable_rate_read(
            string, curve, interpolation=v.params.get("pitch_interpolation", "linear"))
        gain = vel_gain(v.vel)
        if studio:
            from notes.engine.bass_motion import collision, compressed_touch, rattle

            if self.bass_model == 'roundwound':
                gain = compressed_touch(v.vel)
                if not legato and mode != 'mute':
                    rattle(y, sr, rng, v, clank)
            if not legato and self.strike_model == 'fixed':
                collision(y, sr, rng, v, mode, clank)
            if self.bass_profile:
                y = apply_profile(y, sr, self.bass_profile[tuple(STYLES).index(mode)], legato)
        elif style and not legato:
            y = bass_attack(y, sr, rng, v.freq, v.vel, style, clank)
        elif clank and not legato:
            k = min(n, int(0.03 * sr))
            burst = filt(rng.uniform(-1.0, 1.0, k), "bandpass", 3000.0, sr, 0.9) * np.exp(-np.arange(k) / (0.005 * sr))
            y[:k] += clank * v.vel * burst / max(float(np.max(np.abs(burst))), 1e-9) * float(np.max(np.abs(y)))
        if style and not studio:
            y = contact_tone(y, sr, style, v.vel)
        envelope = _gate(gate, n, sr, self.release)
        if stop and gate < n:
            from notes.engine.bass_motion import stop_envelope

            elapsed = np.arange(n-gate)/sr*(.08/self.release)
            target = envelope[gate]*stop_envelope(elapsed, mode)
            envelope[gate:] += stop*(target-envelope[gate:])
        return self.level * gain * y * envelope
