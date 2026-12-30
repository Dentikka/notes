"""An acoustic rock kit by modal synthesis (`notes.engine.drum_physics`): 22" kick, 14"
snare with wires, three toms, hi-hats, crash and ride.

Unlike the drum machine (`DrumKit`), every hit is a little different (fresh mode
scatter, phases and noise per hit), and velocity changes the timbre, not just the level:
a harder hit is brighter, clicks more and starts sharper in pitch.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np

from notes.engine.base import Instrument, RenderContext, Voice
from notes.engine.cymbals import NAMES as CYMBALS
from notes.engine.cymbals import RING_SECONDS, bronze, choke
from notes.engine.cymbals import controls as cymbal_controls
from notes.engine.drum_physics import _membrane_upper_modes, impact, membrane, metal, resonate, wash
from notes.engine.dsp import fade, filt, stable_seed, vel_gain
from notes.engine.hi_hat import opening, plate_hat, stick_gain, unit
from notes.engine.instruments.drums import _clap, _cowbell
from notes.engine.registry import register_instrument
from notes.engine.shell_mics import LENGTH as MIC_TAIL
from notes.engine.shells import SHELLS
from notes.engine.shells import hit as shell_hit
from notes.engine.snare_contact import strike as snare_strike
from notes.ir.gm import GM_DRUM_NAMES

__all__ = ["RockKit"]

#: Fundamentals (Hz) of the kit's heads at tune 0.
_KICK_HZ, _SNARE_HZ = 55.0, 195.0
#: Toms: (fundamental Hz, ring time constant s) — the floor tom rings longest.
_TOM = {"tom_floor": (61.5, 0.29), "tom_lo": (82.0, 0.22), "tom_mid": (118.0, 0.16), "tom_hi": (156.0, 0.13)}


def _time(seconds: float, sr: int) -> np.ndarray:
    return np.arange(max(1, int(seconds * sr))) / sr


def _kick(sr: int, rng: np.random.Generator, vel: float, k: float, d: float, click: float,
          damping: float = 1.3, body: float = 0.3) -> np.ndarray:
    t = _time(0.9 * d, sr)
    head = membrane(t, _KICK_HZ * k, 0.16 * d, rng, strike=0.15, glide=0.35 * vel, n_modes=8, damping=damping)
    # The shell and the ported front head: a short boom an octave up.
    boom = membrane(t, 2.0 * _KICK_HZ * k, 0.05 * d, rng, strike=0.0, n_modes=3)
    beater = impact(t.size, sr, rng, hardness=0.4 + 0.5 * vel, length=0.0012)
    y = head + body * boom + click * (0.6 + 0.8 * vel) * beater
    # Miked inside: boxiness dipped, the beater's click lifted.
    y = filt(y, "peak", 380.0, sr, 1.0, -6.0)
    return filt(filt(y, "peak", 3500.0, sr, 1.0, 4.0 * click), "lowpass", 9000.0, sr, 0.7)


def _snare_modes(value: object) -> tuple[tuple[float, float, float], ...]:
    if not isinstance(value, (tuple, list)) or len(value) > 32:
        raise ValueError('snare_modes needs at most 32 (Hz, amplitude, tau) triples')
    result = []
    for row in value:
        if (not isinstance(row, (tuple, list)) or len(row) != 3
                or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
                       for x in row)):
            raise ValueError('snare_modes needs numeric triples')
        hz, amplitude, tau = row
        if not (20 <= hz <= 20000 and 0 <= amplitude <= 1 and .001 <= tau <= .25):
            raise ValueError('snare_modes requires 20..20000 Hz, amplitude 0..1, tau .001.. .25 s')
        result.append((float(hz), float(amplitude), float(tau)))
    return tuple(result)


def _snare(sr: int, rng: np.random.Generator, vel: float, k: float, d: float, wires: float, rimshot: float,
           damped: bool = False, resonant: bool = False, wire_brightness: float = 0., wire_tau: float = .11,
           snare_modes: tuple[tuple[float, float, float], ...] = ()):
    t = _time(0.7 * d, sr)
    head = membrane(t, _SNARE_HZ * k, 0.09 * d, rng, strike=0.45, glide=0.12 * vel, n_modes=10, damping=1.2)
    # The wires buzz against the snare-side head: noise gated by the head's own motion.
    motion = filt(np.abs(head), "lowpass", 60.0, sr, 0.7)
    motion /= max(float(np.max(motion)), 1e-9)
    buzz = filt(filt(rng.uniform(-1.0, 1.0, t.size), "highpass", 1800.0, sr, 0.7), "lowpass", 11000.0, sr, 0.7)
    body = filt(rng.uniform(-1.0, 1.0, t.size), "bandpass", 450.0, sr, 0.8)
    rattle = (0.85 * buzz + 0.3 * body) * (0.4 * motion + np.exp(-t / (0.16 * d)))
    stick = impact(t.size, sr, rng, hardness=0.7 + 0.3 * vel, length=0.0008)
    if damped or resonant:
        # Direct head motion falls rapidly, leaving a quieter resonant tail.
        u = t / d
        head *= .94 * np.exp(-u / .042)
        head += .038 * np.sin(2 * np.pi * 216. * k * t) * np.exp(-u / .154)
        # Wire contact loses its bright edge before the lower rattle dies away.
        dark = filt(buzz, "lowpass", 3300., sr, .7)
        contact = (1. - np.exp(-u / .003)) * (.8 + .2 * motion)
        rattle = contact * (.66 * dark * np.exp(-u / .082) + .055 * buzz * np.exp(-u / .044)
                            + .22 * body * np.exp(-u / .112))
        stick = filt(stick, "lowpass", 3900., sr, .7)
        if resonant:
            # Effective drum/room peaks, not an identification of individual shell modes.
            # A separate random stream keeps the original rim and stick draws paired.
            modes_rng = np.random.default_rng(stable_seed('snare-resonances', rng.bit_generator.state))
            head = filt(head, "lowpass", 370. * k, sr, .75)
            hard = np.clip((vel - .65) / .3, 0., 1.) ** 2
            modes = snare_modes or ((297., .04, .16), (447., .009 + .033 * hard, .19),
                                    (695., .014, .18), (806., .012, .18), (1406., .009, .15))
            for hz, level, tau in modes:
                if hz * k < .45 * sr:
                    phase = modes_rng.uniform(0., 2. * np.pi)
                    head += level * np.sin(2. * np.pi * hz * k * t + phase) * np.exp(-u / tau)
            rimshot *= .48
            stick *= .45
            rattle *= .58
            rattle += .20 * buzz * contact * np.exp(-u / .045)
    y = head + wires * (0.5 + 0.5 * vel) * rattle + 0.7 * stick
    if rimshot:
        # Stick across head and rim at once: the shell and rim ring, a hard crack on top.
        ring = metal(t, rng, n_modes=12, low=420.0, high=1900.0, tau_low=0.06, tau_high=0.03)
        y = y + rimshot * (0.8 * ring + 0.6 * impact(t.size, sr, rng, hardness=1.0, length=0.0005))
    if resonant:
        y = filt(y, "lowpass", 6700., sr, .7)
    elif damped:
        y = filt(y, "lowpass", 4900., sr, .7)
    if wire_brightness and wires:
        # Direct wire radiation shares the existing contact noise, bypassing
        # the head's lowpass. Keep the RNG sequence and the finite hit length.
        u = t / d
        bright = filt(buzz, "highpass", min(4100., .4 * sr), sr, .7)
        envelope = (1. - np.exp(-u / .002)) * np.exp(-u / wire_tau)
        y += wires * (.5 + .5 * vel) * wire_brightness * bright * envelope
    return y


def _tom(sr: int, rng: np.random.Generator, vel: float, f0: float, d: float, ring: float, *,
         glide: float = .22, glide_time: float = .08, velocity_glide: float = 1.,
         mode_count: int = 7, damping: float = 1.6) -> np.ndarray:
    """Batter head (pitch sagging over ~80 ms after a hard hit), the resonant head a hair
    higher and quieter (a slow beat; a few per cent apart they would wobble like a
    tremolo), the skin's dense upper modes as a quick burst of noise, the stick, the shell."""
    t = _time(4.0 * ring * d + 0.2, sr)
    strength = (1-velocity_glide)+velocity_glide*vel
    extra_state = rng.bit_generator.state if mode_count > 7 else None
    batter = membrane(t, f0, ring * d, rng, strike=0.35, glide=glide * strength,
                      glide_tau=glide_time, n_modes=7, damping=damping)
    if mode_count > 7:
        batter += _membrane_upper_modes(t, f0, ring*d, extra_state, sr, n_modes=mode_count, damping=damping,
                                        glide=glide*strength, glide_tau=glide_time)
    reso = membrane(t, 1.008 * f0, 1.1 * ring * d, rng, strike=0.1,
                    glide=(0.05 * strength)*(glide/.22), glide_tau=glide_time, n_modes=3, damping=damping)
    skin = wash(t, sr, rng, low=0.9 * f0, high=7000.0, tau_low=0.06, tau_high=0.012, tilt=-1.5)
    skin /= max(float(np.max(np.abs(skin))), 1e-9)
    stick = impact(t.size, sr, rng, hardness=0.6 + 0.3 * vel, length=0.0008)
    shell = resonate(stick, sr, ((3.1 * f0, 0.04, 1.0), (5.3 * f0, 0.025, 0.6)))
    return batter + 0.2 * reso + (0.35 + 0.25 * vel) * skin + 0.5 * stick + 0.4 * shell


def _norm(x: np.ndarray) -> np.ndarray:
    return x / max(float(np.sqrt(np.mean(x[: max(1, x.size // 8)] ** 2))), 1e-12)


def _hat(sr: int, rng: np.random.Generator, vel: float, k: float, tau: float, length: float) -> np.ndarray:
    t = _time(length, sr)
    body = wash(t, sr, rng, low=500.0 * k, high=17000.0, tau_low=tau, tau_high=0.7 * tau, tilt=2.5 + vel, bloom=0.002)
    shimmer = metal(t, rng, n_modes=60, low=3000.0 * k, high=14000.0, tau_low=tau, tau_high=0.6 * tau, tilt=-1.0)
    stick = impact(t.size, sr, rng, hardness=0.8 + 0.2 * vel, length=0.0005)
    return _norm(body) + 0.25 * _norm(shimmer) + 1.5 * filt(stick, "highpass", 2000.0, sr, 0.7)


def _pedal_hat(sr: int, rng: np.random.Generator) -> np.ndarray:
    """The two plates clapped shut by the foot: a short 'chick'."""
    t = _time(0.12, sr)
    chick = filt(rng.uniform(-1.0, 1.0, t.size), "bandpass", 4500.0, sr, 1.2) * np.exp(-t / 0.012)
    return chick + 0.5 * _hat(sr, rng, 0.4, 1.0, 0.02, 0.12)


def _crash(sr: int, rng: np.random.Generator, vel: float, k: float, d: float) -> np.ndarray:
    t = _time(4.5 * d, sr)
    body = wash(t, sr, rng, low=300.0 * k, high=18000.0, tau_low=1.6 * d, tau_high=0.6 * d,
                tilt=1.5 + 1.5 * vel, bloom=0.06)
    shimmer = metal(t, rng, n_modes=200, low=300.0 * k, high=12000.0, tau_low=1.5 * d, tau_high=0.6 * d,
                    tilt=0.5, bloom=0.06)
    stick = impact(t.size, sr, rng, hardness=0.9, length=0.0006)
    return fade(_norm(body) + 0.3 * _norm(shimmer) + 2.0 * stick, sr, fade_out=0.3)


def _ride(sr: int, rng: np.random.Generator, vel: float, k: float, d: float) -> np.ndarray:
    """The stick's 'ping' — a short bright flash of dense metal noise around 2–8 kHz, with
    a little tone from the cymbal's mid modes — over a dark wash that rings for seconds."""
    t = _time(3.0 * d, sr)
    ping = wash(t, sr, rng, low=2800.0 * k, high=7500.0, tau_low=0.12, tau_high=0.05, tilt=-1.0)
    tone = metal(t, rng, n_modes=30, low=600.0 * k, high=2400.0 * k, tau_low=0.9 * d, tau_high=0.4 * d, tilt=-2.0)
    body = wash(t, sr, rng, low=350.0 * k, high=9000.0, tau_low=1.8 * d, tau_high=0.6 * d, tilt=-3.0, bloom=0.05)
    stick = impact(t.size, sr, rng, hardness=1.0, length=0.0004)
    y = (0.9 + 0.3 * vel) * _norm(ping) + 0.2 * _norm(tone) + 0.1 * _norm(body) + 1.2 * stick
    return fade(y, sr, fade_out=0.3)


def _cross_stick(sr: int, rng: np.random.Generator, vel: float) -> np.ndarray:
    """Stick laid across the snare, its butt struck on the rim: a hollow woody knock — the
    stick and rim click excite the shell and head, which ring for a few tens of ms."""
    t = _time(0.15, sr)
    click = impact(t.size, sr, rng, hardness=0.75 + 0.2 * vel, length=0.0006)
    click[: int(0.004 * sr)] += 0.3 * rng.uniform(-1.0, 1.0, int(0.004 * sr))
    knock = resonate(click, sr, ((_SNARE_HZ * 2.3, 0.035, 1.0), (520.0, 0.03, 0.8), (1150.0, 0.018, 0.6),
                                 (2300.0, 0.01, 0.35)))
    wires = filt(rng.uniform(-1.0, 1.0, t.size), "highpass", 2500.0, sr, 0.7) * np.exp(-t / 0.03)
    return knock + 0.25 * click + 0.08 * wires


@register_instrument("rock_drums")
@dataclass(frozen=True, kw_only=True)
class RockKit(Instrument):
    """Acoustic rock kit by modal synthesis, addressed like `DrumKit` (GM numbers or
    ``sound`` names: kick, snare, rim, tom_lo/mid/hi, hat, pedal_hat, open_hat, crash, ride, ride_bell, china,
    clap, cowbell).

    `tune` shifts the heads and cymbals in semitones, `decay` scales ring times (a damped
    70s kit ~0.8, an open 80s kit ~1.3), `click` the kick beater's attack, `wires` the
    snare's buzz, `rimshot` how much of each backbeat lands on the rim too. Velocity
    shapes the timbre; closed hats choke the open hat. `kick_damping` controls
    frequency-dependent losses of the kick head; `kick_body` its second-head share.
    Defaults retain the original kit.
    ``damped_snare=True`` shortens the direct head response and darkens the
    wire decay. It can also be toggled on individual snare notes.
    ``resonant_snare=True`` selects a damped head with extra resonances and
    a velocity-sensitive midrange ring. It takes precedence over damped_snare.
    A nonempty ``snare_modes`` selects this mode and replaces its extra ring
    with up to 32 (Hz, amplitude, decay time constant in seconds) triples.
    Tune and decay scale their frequencies and lifetimes. The head remains.
    An empty per-note list restores the kit's regular snare mode selection.
    ``wire_brightness`` (0..2, default 0) adds direct high-passed wire noise.
    ``wire_tau`` (.005.. .2 seconds at decay=1) controls its amplitude decay.
    ``snare_low_mode`` (0..1) adds a short low resonance to the studio
    close pair. Its relative level falls on stronger hits.
    ``rim_response`` (0..1) varies the ringing modes of club rimshots
    with velocity. Bare heads and strokes muted by at least half bypass it.
    ``stick_pulse`` (0..1) adjusts the first milliseconds of snare contact
    with position, rim, pressure and strike velocity.
    ``snare_settle`` (0..1) shapes the early crack, delayed wire buzz
    and hand damping on studio and club snares. Also available per hit.
    Both can be set per snare note. The legacy snare is peak normalized.
    snare_model="studio" or "club" opts into a pressure-calibrated snare.
    hit_position selects centre to outer head (0..1), snare_mute describes
    hand contact (0..1) and wires=0 disengages the snare-side wires.
    Per-note ``tune`` and ``decay`` override their absolute instrument values,
    so one track can tune each drum independently while sharing hat chokes.
    Tune is supported on pitched heads/cymbals/cowbell; decay also on clap.
    Rim and pedal hat do not expose these controls. Longer per-note decays
    extend the render tail without changing note times. Sound-name overrides
    resolve choke groups from the actual sound rather than the placeholder pitch.
    With hat_model="plates" or "long_ring", hat and open_hat accept hat_openness (0 closed,
    1 open). Their defaults are 0 and 1, respectively. A pedal_hat closes the
    plates. Repeated open strikes can overlap. Lowering the pedal damps the
    previous voices from that instant. hat_color (0 dark to 1 bright) selects
    the spectral balance of the cymbal pair. All controls are procedural.
    hat_contact (0..1) adds a short low response and softens high modes
    on closed and part-open stick hits. It leaves pedal hits alone.
    hat_touch (0..1, also per hit) changes the velocity curve with plate
    opening. Softer open strokes retain more level at equal velocity.
    With cymbal_model="bronze" the ride and crash use fixed resonance families.
    Ride notes accept ride_position from 0 (bell) to 1 (bow) in this mode.
    cymbal_focus (0..1) emphasizes the upper bands on the kit or a single
    bronze cymbal strike. It leaves heads and hi-hat unchanged.
    The new ride_bell and china sounds also work on the legacy kit, with a
    shorter maximum tail. cymbal_choke=True grabs the struck cymbal at note
    end and damps all preceding strokes on that plate, including bell and bow.
    "long_ring" adds slow beating modes above half opening, a brighter
    contact and a separate foot-closing envelope. Its optional hat_diffusion
    (0..1) replaces part of the narrow modal energy with a dense metallic tail.
    ``tom_glide`` sets the initial relative frequency lift at full strength,
    ``tom_glide_time`` its relaxation time, separately from amplitude decay.
    ``tom_velocity_glide`` mixes fixed strength (0) with nominal velocity (1).
    The secondary head retains its original proportional lift. These controls
    accept per-note overrides on toms only. Defaults preserve the previous
    waveforms; fitted controls do not identify a real head/contact or a preset.
    ``tom_modes=7..512`` adds higher ideal circular-membrane eigenfrequencies
    above the legacy seven using a separate generated random stream. The old
    low modes, stick and noise are not redrawn. ``tom_damping`` controls the
    frequency-dependent loss exponent of both heads. Defaults 7/1.6 preserve the
    old source. These controls accept tom-only per-note overrides. Additional
    modes are limited below Nyquist at the maximum prescribed glide; amplitudes
    and losses remain empirical, not a spatial/coupled physical head solution.

    shell_model="studio" switches the kick and four toms to a close-mic
    response with two tension relaxation times on each tom. Also selectable
    per note. The extra low floor tom uses sound="tom_floor" or MIDI 41.
    In studio mode, hit_position ranges from 0 (centre) to 1 (edge).
    tom_glide and tom_glide_time scale the two glides relative to the
    default settings. Each tom_modes step above 7 adds one high mode.
    In a track, shell_overheads and shell_ambience add two stereo
    microphone pairs to the kick and toms. Both gains range from 0 to 1.
    A direct voice() call always returns the close microphone.
    In studio mode kick_rebound and floor_contact (0..1) control the
    secondary beater transient and floor tom head pulse respectively.
    floor_rebound (0..1) shapes the stick pulse and its high-frequency decay.
    floor_impact (0..1) separates the first pressure cycle from the
    head response and changes its asymmetry with strike velocity.
    floor_ring (0..1) adds a slower, velocity-sensitive decay to four
    resonances after 100 ms at normal decay.
    floor_strike (0..1) adds up to 4 dB of short upper head modes and
    stick contact on the floor tom. The controls also work on individual hits.
    """

    program: int | None = 0
    tune: float = 0.0
    decay: float = 1.0
    click: float = 0.6
    kick_damping: float = 1.3
    kick_body: float = 0.3
    wires: float = 0.8
    rimshot: float = 0.3
    level: float = 0.9
    tom_glide: float = .22
    tom_glide_time: float = .08
    tom_velocity_glide: float = 1.
    tom_modes: int = 7
    tom_damping: float = 1.6
    damped_snare: bool = False
    resonant_snare: bool = False
    wire_brightness: float = 0.
    wire_tau: float = .11
    snare_modes: tuple[tuple[float, float, float], ...] = ()
    hat_model: str = "legacy"
    hat_color: float = 0.
    hat_diffusion: float = 0.
    cymbal_model: str = "legacy"
    cymbal_focus: float = 0.
    shell_model: str = 'legacy'
    shell_overheads: float = 0.
    shell_ambience: float = 0.
    snare_model: str = 'legacy'
    kick_rebound: float = 0.
    floor_contact: float = 0.
    floor_strike: float = 0.
    floor_rebound: float = 0.
    snare_settle: float = 0.
    stick_pulse: float = 0.
    rim_response: float = 0.
    snare_low_mode: float = 0.
    # Delay the high wire response relative to the stick on studio hits.
    wire_bloom: float = 0.
    hat_contact: float = 0.
    hat_touch: float = 0.
    floor_ring: float = 0.
    floor_impact: float = 0.

    @classmethod
    def acoustic(cls, **overrides):
        """Studio shells, close snare and bronze cymbals with control over strike position."""
        options = dict(snare_model='studio', rimshot=0., shell_model='studio', hat_model='plates',
                       hat_color=.24, cymbal_model='bronze')
        return cls(**{**options, **overrides})

    def __post_init__(self) -> None:
        if self.snare_model not in ('legacy', 'studio', 'club'):
            raise ValueError('snare_model must be legacy, studio or club')
        object.__setattr__(self, 'snare_settle', unit(self.snare_settle, 'snare_settle'))
        object.__setattr__(self, 'stick_pulse', unit(self.stick_pulse, 'stick_pulse'))
        object.__setattr__(self, 'rim_response', unit(self.rim_response, 'rim_response'))
        object.__setattr__(self, 'snare_low_mode', unit(self.snare_low_mode, 'snare_low_mode'))
        object.__setattr__(self, 'wire_bloom', unit(self.wire_bloom, 'wire_bloom'))
        if self.wire_bloom and self.snare_model != 'studio':
            raise ValueError('wire_bloom requires a studio snare')
        if self.snare_low_mode and self.snare_model != 'studio':
            raise ValueError('snare_low_mode requires a studio snare')
        if self.rim_response and self.snare_model != 'club':
            raise ValueError('rim_response requires a club snare')
        if self.stick_pulse and self.snare_model == 'legacy':
            raise ValueError('stick_pulse requires a studio or club snare')
        if self.snare_settle and self.snare_model == 'legacy':
            raise ValueError('snare_settle requires a studio or club snare')
        if self.snare_model != 'legacy':
            unit(self.wires, 'wires')
            unit(self.rimshot, 'rimshot')
            if self.snare_modes or self.resonant_snare or self.damped_snare:
                raise ValueError('legacy snare modes and flags require snare_model=legacy')
        if self.shell_model not in ('legacy', 'studio'):
            raise ValueError('shell_model must be legacy or studio')
        for key in ('kick_rebound', 'floor_contact', 'floor_strike', 'floor_rebound', 'floor_ring', 'floor_impact'):
            value = unit(getattr(self, key), key)
            if value and self.shell_model != 'studio':
                raise ValueError(f'{key} requires studio shells')
            object.__setattr__(self, key, value)
        for key in ('shell_overheads', 'shell_ambience'):
            object.__setattr__(self, key, unit(getattr(self, key), key))
        if self.cymbal_model not in ('legacy', 'bronze'):
            raise ValueError('cymbal_model must be legacy or bronze')
        object.__setattr__(self, 'cymbal_focus', unit(self.cymbal_focus, 'cymbal_focus'))
        if self.cymbal_focus and self.cymbal_model != 'bronze':
            raise ValueError('cymbal_focus requires bronze')
        if self.hat_model not in ('legacy', 'plates', 'long_ring'):
            raise ValueError('hat_model must be legacy, plates or long_ring')
        object.__setattr__(self, 'hat_color', unit(self.hat_color, 'hat_color'))
        object.__setattr__(self, 'hat_diffusion', unit(self.hat_diffusion, 'hat_diffusion'))
        object.__setattr__(self, 'hat_contact', unit(self.hat_contact, 'hat_contact'))
        if self.hat_contact and self.hat_model == 'legacy':
            raise ValueError('hat_contact requires plates or long_ring')
        object.__setattr__(self, 'hat_touch', unit(self.hat_touch, 'hat_touch'))
        if self.hat_touch and self.hat_model == 'legacy':
            raise ValueError('hat_touch requires plates or long_ring')
        if self.hat_diffusion and self.hat_model != 'long_ring':
            raise ValueError('hat_diffusion requires long_ring')
        if self.hat_color and self.hat_model == 'legacy':
            raise ValueError('hat_color requires plates or long_ring')
        object.__setattr__(self, 'snare_modes', _snare_modes(self.snare_modes))
        if not isinstance(self.damped_snare, bool):
            raise ValueError('damped_snare must be boolean')
        if not isinstance(self.resonant_snare, bool):
            raise ValueError('resonant_snare must be boolean')
        for key, lo, hi in (('wire_brightness', 0., 2.), ('wire_tau', .005, .2)):
            value = getattr(self, key)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not lo <= value <= hi):
                raise ValueError(f'{key} must be in [{lo}, {hi}]')
            object.__setattr__(self, key, float(value))
        if not np.isfinite(self.tune):
            raise ValueError('tune must be finite')
        if not np.isfinite(self.decay) or self.decay <= 0:
            raise ValueError('decay must be finite and positive')
        for name, value in self._note_controls({'tom_glide': self.tom_glide, 'tom_glide_time': self.tom_glide_time,
                'tom_velocity_glide': self.tom_velocity_glide, 'tom_modes': self.tom_modes,
                'tom_damping': self.tom_damping}).items():
            object.__setattr__(self, name, value)
        if not np.isfinite(self.kick_damping) or self.kick_damping <= 0:
            raise ValueError("kick_damping must be finite and positive")
        if not np.isfinite(self.kick_body) or self.kick_body < 0:
            raise ValueError("kick_body must be finite and nonnegative")

    def to_spec(self):
        spec = super().to_spec()
        if self.snare_model == 'legacy':
            spec.pop('snare_model')
        if self.shell_model == 'legacy':
            spec.pop('shell_model')
        for key in ('shell_overheads', 'shell_ambience', 'kick_rebound', 'floor_contact', 'floor_ring', 'floor_impact',
                    'floor_strike', 'floor_rebound', 'snare_settle', 'stick_pulse', 'rim_response', 'snare_low_mode',
                    'wire_bloom', 'hat_contact', 'hat_touch'):
            if not getattr(self, key):
                spec.pop(key)
        return spec

    def release_time(self) -> float:
        return self._tail(self.decay)

    def _tail(self, decay):
        tail = (8.06 if self.hat_model == 'long_ring' else 4.5)*decay + .1
        if self.cymbal_model == 'bronze':
            tail = max(tail, RING_SECONDS*decay+.1)
        if self.shell_overheads or self.shell_ambience:
            tail = max(tail, 3.65*decay + MIC_TAIL, 1.16*decay+.2+MIC_TAIL)
        return max(.38, tail) if self.hat_model != 'legacy' else tail

    @staticmethod
    def _note_controls(params: Mapping[str, object]) -> dict[str, float | int]:
        controls = {}
        for name in ('tune', 'decay', 'tom_glide', 'tom_glide_time', 'tom_velocity_glide', 'tom_modes', 'tom_damping'):
            if name not in params:
                continue
            if name == 'tom_modes':
                raw = params[name]
                if (not isinstance(raw, (int, np.integer)) or isinstance(raw, (bool, np.bool_))
                        or not 7 <= raw <= 512):
                    raise ValueError('tom_modes must be an integer from 7 to 512')
                controls[name] = int(raw)
                continue
            try:
                value = float(params[name])
            except (TypeError, ValueError) as error:
                raise ValueError(f'per-note {name} must be finite') from error
            if (not np.isfinite(value) or (name in ('decay', 'tom_glide_time') and value <= 0)
                    or (name == 'tom_glide' and value < 0)
                    or (name == 'tom_damping' and value < 0)
                    or (name == 'tom_velocity_glide' and not 0 <= value <= 1)):
                raise ValueError(f'per-note {name} must be finite and inside its documented range')
            controls[name] = value
        return controls

    def release_time_for(self, params: Mapping[str, object]) -> float:
        controls = self._note_controls(params)
        cymbal_controls(params)
        if 'cymbal_focus' in params and self.cymbal_model != 'bronze':
            raise ValueError('cymbal_focus requires bronze')
        if 'ride_position' in params and self.cymbal_model != 'bronze':
            raise ValueError('ride_position requires the bronze model')
        if 'hat_openness' in params:
            if self.hat_model == 'legacy':
                raise ValueError('hat_openness requires plates or long_ring')
            unit(params['hat_openness'], 'hat_openness')
        return self._tail(controls.get('decay', self.decay))

    def choke_groups(self) -> Mapping[int, str]:
        return {} if self.hat_model != 'legacy' else {42: "hat", 44: "hat", 46: "hat"}

    def choke_group_for(self, pitch: float, params: Mapping[str, object]) -> str | None:
        if self.hat_model != 'legacy':
            return None  # Continuous pressure loss is applied in the track renderer.
        if params.get('sound'):
            return 'hat' if params['sound'] in ('hat', 'pedal_hat', 'open_hat') else None
        return super().choke_group_for(pitch, params)

    def _sounds(self, sr: int, vel: float) -> dict[str, tuple[Callable[[np.random.Generator], np.ndarray], float]]:
        k, d = 2.0 ** (self.tune / 12.0), self.decay
        sounds = {
            "kick": (lambda r: _kick(sr, r, vel, k, d, self.click, self.kick_damping, self.kick_body), 0.95),
            "snare": (lambda r: _snare(sr, r, vel, k, d, self.wires, self.rimshot,
                                        self.damped_snare, self.resonant_snare or bool(self.snare_modes),
                                        self.wire_brightness, self.wire_tau, self.snare_modes), 0.8),
            "rim": (lambda r: _cross_stick(sr, r, vel), 0.45),
            "hat": (lambda r: _hat(sr, r, vel, k, 0.035 * d, 0.25), 0.28),
            "pedal_hat": (lambda r: _pedal_hat(sr, r), 0.22),
            "open_hat": (lambda r: _hat(sr, r, vel, k, 0.45 * d, 2.0 * d), 0.3),
            "crash": (lambda r: _crash(sr, r, vel, k, d), 0.42),
            "ride": (lambda r: _ride(sr, r, vel, k, d), 0.3),
            "clap": (lambda r: _clap(sr, r, d), 0.6),
            "cowbell": (lambda r: _cowbell(sr, r, k, d), 0.45),
        }
        for name, (f0, ring) in _TOM.items():
            sounds[name] = (lambda r, f=f0, g=ring: _tom(sr, r, vel, f * k, d, g,
                glide=self.tom_glide, glide_time=self.tom_glide_time, velocity_glide=self.tom_velocity_glide,
                mode_count=self.tom_modes, damping=self.tom_damping), 0.75)
        return sounds

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        name = v.params.get("sound") or GM_DRUM_NAMES.get(int(round(v.pitch)))
        if 'hat_touch' in v.params and (name not in ('hat', 'open_hat') or self.hat_model == 'legacy'):
            raise ValueError('hat_touch requires a stick hit on plates or long_ring')
        snare = v.params.get('snare_model', self.snare_model)
        if 'snare_model' in v.params and (name != 'snare' or snare not in ('legacy', 'studio', 'club')):
            raise ValueError('snare_model requires a snare and legacy, studio or club')
        active = name == 'snare' and snare != 'legacy'
        if not active and any(k in v.params for k in ('snare_mute', 'wires', 'rimshot')):
            raise ValueError('snare_mute, wires and rimshot require a studio or club snare')
        shell = v.params.get('shell_model', self.shell_model)
        if 'shell_model' in v.params and (name not in SHELLS or shell not in ('legacy', 'studio')):
            raise ValueError('shell_model requires a kick or tom, and legacy or studio')
        if 'hit_position' in v.params and not active and (name not in SHELLS or shell != 'studio'):
            raise ValueError('hit_position requires a studio kick or tom, or a studio or club snare')
        cymbal_controls(v.params, name)
        if 'cymbal_focus' in v.params and self.cymbal_model != 'bronze':
            raise ValueError('cymbal_focus requires bronze')
        if 'ride_position' in v.params and self.cymbal_model != 'bronze':
            raise ValueError('ride_position requires the bronze model')
        controls = self._note_controls(v.params)
        for key, target in (('kick_rebound', 'kick'), ('floor_contact', 'tom_floor'), ('floor_strike', 'tom_floor'),
                            ('floor_rebound', 'tom_floor'), ('floor_ring', 'tom_floor'), ('floor_impact', 'tom_floor')):
            if key in v.params:
                if shell != 'studio' or name != target:
                    raise ValueError(f'{key} requires a studio {target} hit')
                controls['shell_model'] = shell
                controls[key] = unit(v.params[key], key)
        if 'snare_model' in v.params:
            controls['snare_model'] = snare
            if snare != 'club':
                controls['rim_response'] = 0.
            if snare != 'studio':
                controls['snare_low_mode'] = 0.
                controls['wire_bloom'] = 0.
        if active:
            for key in ('wires', 'rimshot'):
                if key in v.params:
                    controls[key] = unit(v.params[key], key)
        for key in ('damped_snare', 'resonant_snare', 'wire_brightness', 'wire_tau', 'snare_modes',
                    'snare_settle', 'stick_pulse', 'rim_response', 'snare_low_mode', 'wire_bloom'):
            if key in v.params:
                if name != 'snare':
                    raise ValueError(f'{key} requires a snare sound')
                controls[key] = v.params[key]
        if 'tune' in controls and name in ('rim', 'pedal_hat', 'clap'):
            raise ValueError(f'per-note tune is unsupported for {name}')
        if 'decay' in controls and name in ('rim', 'pedal_hat'):
            raise ValueError(f'per-note decay is unsupported for {name}')
        if any(key.startswith('tom_') for key in controls) and name not in _TOM:
            raise ValueError('per-note tom glide controls require a tom sound')
        kit = replace(self, **controls) if controls else self
        if active:
            position = unit(v.params.get('hit_position', 0.), 'hit_position')
            mute = unit(v.params.get('snare_mute', 0.), 'snare_mute')
            return snare_strike(kit, ctx.sr, rng, v.vel, position, mute)
        sounds = kit._sounds(ctx.sr, float(np.clip(v.vel, 0.0, 1.0)))
        if name not in sounds and name not in CYMBALS:
            raise ValueError(f"The rock kit has no sound for {name or v.pitch!r}; sounds: {', '.join(sounds)}")
        if 'hat_openness' in v.params and kit.hat_model == 'legacy':
            raise ValueError('hat_openness requires plates or long_ring')
        gap = opening(v.pitch, v.params) if kit.hat_model != 'legacy' else None
        if gap is not None:
            y = plate_hat(ctx.sr, rng, float(np.clip(v.vel, 0., 1.)), 2.**(kit.tune/12.),
                          kit.decay, gap, kit.hat_color, pedal=name == 'pedal_hat',
                          loose=kit.hat_model == 'long_ring', diffusion=kit.hat_diffusion, contact=kit.hat_contact)
            peak = .22 if name == 'pedal_hat' else .28+.02*gap
            if name != 'pedal_hat':
                touch = unit(v.params.get('hat_touch', kit.hat_touch), 'hat_touch')
                peak *= stick_gain(v.vel, gap, touch)
        elif name in CYMBALS and (kit.cymbal_model == 'bronze' or name in ('ride_bell', 'china')):
            y = bronze(ctx.sr, rng, name, float(np.clip(v.vel, 0., 1.)), 2.**(kit.tune/12.),
                       kit.decay, v.params.get('ride_position'), focus=v.params.get('cymbal_focus', kit.cymbal_focus))
            if kit.cymbal_model == 'legacy':
                y = fade(y[:max(2, ctx.samples(4.5*kit.decay))], ctx.sr, fade_out=.25*kit.decay)
            peak = {'ride': .30, 'ride_bell': .30, 'crash': .42, 'china': .39}[name]
        else:
            make, peak = sounds[name]
            if name in SHELLS and shell == 'studio':
                pos = unit(v.params.get('hit_position', .15 if name == 'kick' else .35), 'hit_position')
                y = shell_hit(kit, name, ctx.sr, rng, v.vel, pos)
                return self.level * fade(y, ctx.sr, fade_out=.005)
            y = make(rng)
        y = y / max(float(np.max(np.abs(y))), 1e-9) * peak
        y = self.level * vel_gain(v.vel) * fade(y, ctx.sr, fade_out=0.005)
        return choke(y, ctx.sr, ctx.samples(v.dur)) if v.params.get('cymbal_choke') else y
