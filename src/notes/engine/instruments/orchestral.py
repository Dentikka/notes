"""Procedural piano and bowed strings; no recorded samples required."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.signal import lfilter

from notes.engine import bow_texture, cello_contact, key_return, violin_bridge
from notes.engine.articulation import _partial_gain_points, _unison_strings, pitch_curve
from notes.engine.base import Instrument, RenderContext, Voice
from notes.engine.bow_phrase import (
    bow_curves,
    bow_fluctuations,
    bow_levels,
    bow_response,
    bow_sensitivity,
    bow_variation,
    bowed_vibrato,
    colour_control,
    layered_variation,
    response_gains,
    shift_envelope,
    slow_excursion,
    soften_changes,
    string_response_path,
    string_responses,
    variation_layers,
    variation_scale,
    vibrato_colour,
    vibrato_profile,
)
from notes.engine.bow_turn import damp_turns, turn_curves
from notes.engine.dampers import render_graded, render_release
from notes.engine.dsp import adsr, biquad, filt, vel_gain
from notes.engine.hammer import _radiation_loss_scale, _upper_controls
from notes.engine.piano_impact import _impact_controls, impact_duration, piano_impact
from notes.engine.registry import register_instrument
from notes.engine.restrike import PianoVoice
from notes.engine.restrike import strength as restrike_strength
from notes.engine.sympathetic import validate_resonance
from notes.ir.dynamics import bow_dynamics_points


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def _hammer_speed_points(value: object) -> tuple[tuple[float, float], ...]:
    """Explicit monotone MIDI-velocity to initial-speed calibration; empty is legacy."""
    if not isinstance(value, (tuple, list)) or len(value) > 64:
        raise ValueError('hammer_speed_points needs at most 64 velocity/speed rows')
    result = []
    for row in value:
        if not isinstance(row, (tuple, list)) or len(row) != 2:
            raise ValueError('hammer_speed_points rows need velocity and speed')
        try:
            velocity, speed = (float(x) for x in row)
        except (TypeError, ValueError) as error:
            raise ValueError('hammer_speed_points needs finite velocity/speed values') from error
        if not np.isfinite((velocity, speed)).all() or not 0 <= velocity <= 1 or not 0 <= speed <= 4:
            raise ValueError('hammer_speed_points needs velocity in [0,1] and speed in [0,4]')
        if result and (velocity <= result[-1][0] or speed < result[-1][1]):
            raise ValueError('hammer_speed_points velocities must increase and speeds must not decrease')
        result.append((velocity, speed))
    if result and (len(result) < 2 or result[0][0] != 0 or result[-1][0] != 1):
        raise ValueError('hammer_speed_points must cover velocity 0 through 1')
    return tuple(result)


def _body_eq_bands(value: object) -> tuple[tuple[float, float, float], ...]:
    """Validate small, explicit (Hz, Q, dB) equalizer recipes, including JSON lists."""
    if not isinstance(value, (list, tuple)) or len(value) > 8:
        raise ValueError('body_eq needs at most eight (frequency, Q, gain_db) bands')
    result = []
    for band in value:
        if not isinstance(band, (list, tuple)) or len(band) != 3:
            raise ValueError('body_eq bands need (frequency, Q, gain_db)')
        try:
            frequency, q, gain = (float(v) for v in band)
        except (TypeError, ValueError) as error:
            raise ValueError('body_eq bands must contain finite numbers') from error
        if (not np.isfinite((frequency, q, gain)).all() or frequency < 5
                or not .05 <= q <= 50 or not -48 <= gain <= 24):
            raise ValueError('body_eq needs Hz >= 5, .05 <= Q <= 50 and -48 <= gain_db <= 24')
        if gain:
            result.append((frequency, q, gain))
    return tuple(result)


def _body_equalize(wave: np.ndarray, sr: int, bands: tuple[tuple[float, float, float], ...],
                   release: float) -> np.ndarray:
    """Causal per-voice EQ; require its estimated decay to fit the declared release."""
    coefficients = []
    decay = 0.
    for frequency, q, gain in bands:
        if frequency >= sr*.49:
            raise ValueError('body_eq frequency must be below .49 of the sample rate')
        b, a = biquad('peak', frequency, sr, q, gain)
        if np.array_equal(b, a):
            continue
        radius = float(np.max(abs(np.roots(a))))
        if radius >= 1:
            raise ValueError('body_eq filter is not stable')
        decay += np.log(1e-3)/np.log(radius)/sr if radius else 0.
        coefficients.append((b, a))
    if decay > release:
        raise ValueError('body_eq decay exceeds release; increase release or reduce filter Q')
    for b, a in coefficients:
        wave = lfilter(b, a, wave)
    if coefficients and len(wave):
        count = min(len(wave), max(2, round(.002*sr)))
        wave[-count:] *= np.linspace(1., 0., count)
    return wave


def _piano_scale(rows):
    if not isinstance(rows, (list, tuple)) or len(rows) > 128:
        raise ValueError("string_scale requires at most 128 rows")
    points = []
    for row in rows:
        if (not isinstance(row, (list, tuple)) or len(row) != 4
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in row)):
            raise ValueError("string_scale expects (MIDI key, stiffness, upper_db, upper_loss)")
        pitch, stiffness, db, loss = row
        if not 0 <= pitch <= 127 or (points and pitch <= points[-1][0]) or not 1e-8 <= stiffness <= .05:
            raise ValueError("string_scale needs increasing MIDI keys and stiffness in [1e-8, .05]")
        _upper_controls(db, loss)
        points.append(tuple(map(float, row)))
    return tuple(points)


@register_instrument("piano")
@dataclass(frozen=True, kw_only=True)
class Piano(Instrument):
    """Hammered inharmonic strings, unison beating and velocity-dependent felt.

    sustain is fundamental T60 at A3. Per-note pedal=True lets the string ring
    after key release. Track.sustain_pedal schedules lift and release independently
    of the key gate. The original per-note pedal=True still forces a free ring.
    damper_model="felt" adds register-dependent damping after release. The
    release control scales its time constants relative to .18 s. undamped_from
    optionally selects the first key with no damper. Per-note undamped=False
    overrides this threshold. sympathetic > 0 additionally enables a shared
    string bank at the track level. A zero-velocity note opens its damper
    without exciting a hammer. resonance_time scales receiver lifetimes.
    Per-note undamped=True also free-rings without a pedal event; it models the
    absence of a key damper, not sympathetic resonance or a universal key range.
    In hammer models, damper_model="graded" uses separate fundamental and
    overtone losses. felt_return (0..1) adjusts contact lag under the
    pedal and residual decay in the damped register.
    pedal_contact (0..1) adds progressive contact before the returning
    pedal damper seats. It requires felt_return and leaves dry notes alone.
    treble_catch (0..1) delays first felt contact on short dry upper
    notes below MIDI 89. It fades out for holds of 120 ms and longer.
    With repeat_lift=True, a later press on the same key
    lifts the damper on its residual vibration, including with no pedal.
    key_return (0..3, also per note) adds a separate mechanical return
    at physical key-up, including under pedal and on undamped treble keys.
    With graded dampers, restrike (0..1) feeds the remaining modal motion
    of that key back into the next hammer contact on its track.
    repetition_damping (0..1) shortens the damper lag during a quick return
    to the same key. Physical gate and controller times remain unchanged.
    hammer_reset (0..1) reduces the launch speed of separated soft repeats
    with a key-up gap below 106 ms. Explicit hammer_speed takes precedence.
    repeat_touch (0..1) strengthens light repetitions at longer gaps as
    the interval shortens. It skips alternating half- and whole-step
    gestures and leaves timing and the first attack unchanged.
    forte_reset (0..1) reduces hammer travel during loud, separated
    same-key repetitions without sustained pedal.
    rapid_touch (0..1) models the rise and loss of hammer speed in a
    fast run of at least three soft same-key strokes.
    escapement (0..1) adds near-missed launches during fast soft runs
    with rapid_touch, recovering as the action spends time unloaded.
    The correction fades out as sustain pedal depth increases.
    brightness controls hammer hardness, detune is unison spread in cents.
    model="soundboard" enables hammer-position coloration and two-stage decay;
    model="hammer" integrates a nonlinear felt contact exciting string modes.
    model="hammer_damped" additionally softens the modal readout above A2; it is
    an experimental register correction, not a complete soundboard model.
    attack_presence=0..1 adds a small upper-register onset lift in hammer models;
    the default 0 preserves the accepted hammer_damped timbre.
    hammer_mass_scale=0.25..4 multiplies the hammer mass in the contact models;
    individual notes may override it with the same parameter. Default 1 preserves
    the original impact. This control is unused by legacy and soundboard models.
    Per-note stiffness overrides the inharmonicity coefficient in hammer models;
    it must be finite and nonnegative. Other models retain their existing controls.
    Optional partial_gain_points uses the same time/gain rows as BowedString,
    but addresses dispersive mode groups, including their detuned partners.
    It changes only readout, not contact forces, modal damping or frequencies.
    Nonempty curves are supported only by hammer and hammer_damped models.
    Optional unison_strings=1..3 uses equally weighted free-ring components,
    symmetrically detuned around each mode by up to detune cents. None preserves
    the original unequal two-component readout. This is an equivalent-string
    readout, not a new coupled-string hammer simulation. Notes may override it.
    Optional hammer_speed_points maps velocity 0..1 to initial speed 0..4 model
    m/s, with linear interpolation. Empty retains the original affine mapping.
    It changes nonlinear felt contact, not output gain. Per-note hammer_speed
    overrides the curve; None restores the original mapping for that note.
    felt_stiffness_scale changes felt contact hardness, independently of bending
    stiffness. contact_oversample refines integration without changing modes.
    radiation_compensation is a scalar from synthetic impact-state readout power;
    it preserves relative partials and does not identify physical radiation.
    radiation_loss_scale independently scales extra frequency-dependent damping
    in hammer_damped, including during contact; one preserves the old losses.
    Optional string_scale rows (MIDI key, stiffness B, upper_db, upper_loss)
    specify the hammer_damped register response. Interpolate log stiffness,
    readout dB and radiation loss multiplier in key number, clamping the
    endpoints. Upper controls fade in at 2.8 to 4.2 kHz, sparing the fundamental.
    Per-note stiffness still wins over the table.
    Optional impact_gain adds a designed nonharmonic modal impact after string
    damping. It is not measured action noise or a coupled soundboard model.
    impact_decay is T60 at 200 Hz; color, velocity power and delay are independent.
    All five controls may be overridden on notes; zero gain keeps the old source.
    legacy preserves the original renderer.
    """

    program: int | None = 0
    model: str = "legacy"
    attack_presence: float = 0.0
    hammer_mass_scale: float = 1.0
    sustain: float = 8.0
    brightness: float = 0.65
    detune: float = 1.4
    unison_strings: int | None = None
    stiffness: float = 0.00012
    hammer: float = 0.035
    release: float = 0.18
    level: float = 0.45
    partial_gain_points: tuple[tuple[float, ...], ...] = ()
    hammer_speed_points: tuple[tuple[float, float], ...] = ()
    felt_stiffness_scale: float = 1.0
    contact_oversample: int = 1
    radiation_compensation: float = 0.0
    radiation_loss_scale: float = 1.0
    string_scale: tuple[tuple[float, float, float, float], ...] = ()
    impact_gain: float = 0.0
    impact_decay: float = .18
    impact_color: float = .5
    impact_velocity_power: float = 1.0
    impact_delay: float = 0.0
    damper_model: str = 'legacy'
    repeat_lift: bool = False
    restrike: float = 0.
    repetition_damping: float = 0.
    # Reduce hammer speed after very short key-up intervals at soft dynamics.
    hammer_reset: float = 0.
    repeat_touch: float = 0.
    rapid_touch: float = 0.
    key_return: float = 0.
    undamped_from: int | None = None
    ring_method: str = 'direct'
    register_model: str = 'uniform'
    grand_body: float = 0.
    board_bloom: float = 0.
    stretch_tuning: float = 0.
    unison_motion: float = 0.
    sympathetic: float = 0.
    resonance_time: float = 1.
    resonance_diffusion: float = 0.
    resonance_only: bool = False
    touch_voicing: float = 0.
    felt_colour: float = field(default=0., kw_only=True)
    colour_profile: tuple[tuple[float, ...], ...] = field(default=(), kw_only=True)
    fundamental_loss: tuple[float, float] = (0., 0.)
    treble_board: float = 0.
    frame_softness: float = field(default=0., kw_only=True)
    stereo_width: float = 0.
    keyboard_spread: float = 1.
    pair_profile: tuple[tuple[float, ...], ...] = field(default=(), kw_only=True)
    escapement: float = 0.
    forte_reset: float = field(default=0., kw_only=True)
    felt_return: float = 0.
    pedal_contact: float = 0.
    treble_catch: float = field(default=0., kw_only=True)
    ring_balance: tuple[float, ...] = field(default=(), kw_only=True)
    treble_unisons: tuple = field(default=(), kw_only=True)

    @classmethod
    def grand(cls, **overrides):
        """Close grand with graduated hammer contact and two-stage radiation.

        register_model='balanced' eases the early decay and lifts H2-H4
        in the middle register. 'scaled' keeps just the graduated action
        and 'uniform' bypasses both changes. grand_body independently
        controls the short unpitched board response. board_bloom (0..1)
        shifts energy to longer-lived board modes. treble_board (0..1)
        extends the high board response from C7 upward. frame_softness (0..1)
        softens the first 140 ms of low frame vibration on upper keys.
        string_scale sets the
        inharmonicity law. Per-note hammer_mass_scale and felt_stiffness_scale
        replace the graduated values, as do non-unit constructor values.
        stretch_tuning (0..1) lowers the bass and raises the treble around
        A4, including sympathetic strings. Zero keeps equal temperament.
        unison_motion (0..1) varies free-string beating by harmonic order
        on keys 70 to 88. Explicit unison_strings overrides this control.
        touch_voicing (0..1) softens the third and fourth partials
        on gentle strikes between MIDI 50 and 83. Velocity .76 and up
        keeps the full response. This changes radiation only.
        felt_colour (0..1) varies upper-mode brightness with velocity
        below MIDI 75. It does not change hammer contact or decay rates.
        colour_profile applies three octave-band corrections per key and
        velocity anchor from fit_grand_colour. Keep felt_colour at the
        same setting used when measuring the synthesized notes.
        ring_balance adjusts the whole string sound in dB/s at MIDI
        24, 36, ..., 108. It leaves the first 160 ms and key noise alone
        and stops accumulating after one second of correction.
        fundamental_loss adds dB/s to the ringing fundamental at nominal
        sustain. The first value covers MIDI 60-88 and the second 92 and
        up, with linear transitions and no effect at or below MIDI 57.
        treble_unisons rows override individual fundamentals with
        (key, cents, partner share, extra loss in dB/s). Explicit string
        counts override the rows. Unmeasured keys retain the register model.
        pair_profile optionally sets (key, position, early width, late width)
        for a measured microphone pair. Use stereo_width=1 for its full width.
        stereo_width from -1 to 1 enables a virtual pair in the track
        mixer. Positive places the bass on the left, negative mirrors
        the pair. Zero keeps mono. keyboard_spread (0..1) scales only
        the level differences between registers, leaving the phase
        component alone. Track pan narrows the pair toward
        either edge. Direct voice calls always return the mono carrier.
        No tuning offset or sustain pedal is applied automatically.
        """
        from notes.engine.grand import string_scale

        options = dict(model='hammer_damped', ring_method='blocks', damper_model='felt', grand_body=1.,
                       undamped_from=89, register_model='grand', string_scale=string_scale())
        return cls(**{**options, **overrides})

    def to_spec(self):
        spec = super().to_spec()
        if self.register_model == 'uniform':
            spec.pop('register_model')
        if not self.grand_body:
            spec.pop('grand_body')
        if not self.board_bloom:
            spec.pop('board_bloom')
        if not self.treble_board:
            spec.pop('treble_board')
        if not self.frame_softness:
            spec.pop('frame_softness')
        if not self.stereo_width:
            spec.pop('stereo_width')
        if not self.pair_profile:
            spec.pop('pair_profile')
        if self.keyboard_spread == 1.:
            spec.pop('keyboard_spread')
        if not self.stretch_tuning:
            spec.pop('stretch_tuning')
        if not self.unison_motion:
            spec.pop('unison_motion')
        if not self.treble_unisons:
            spec.pop('treble_unisons')
        if not self.touch_voicing:
            spec.pop('touch_voicing')
        if not self.felt_colour:
            spec.pop('felt_colour')
        if not self.colour_profile:
            spec.pop('colour_profile')
        if not any(self.fundamental_loss):
            spec.pop('fundamental_loss')
        if not self.ring_balance:
            spec.pop('ring_balance')
        if not self.repeat_lift:
            spec.pop('repeat_lift')
        if not self.restrike:
            spec.pop('restrike')
        if not self.repetition_damping:
            spec.pop('repetition_damping')
        if not self.hammer_reset:
            spec.pop('hammer_reset')
        if not self.repeat_touch:
            spec.pop('repeat_touch')
        if not self.rapid_touch:
            spec.pop('rapid_touch')
        if not self.escapement:
            spec.pop('escapement')
        if not self.forte_reset:
            spec.pop('forte_reset')
        if not self.felt_return:
            spec.pop('felt_return')
        if not self.pedal_contact:
            spec.pop('pedal_contact')
        if not self.treble_catch:
            spec.pop('treble_catch')
        if not self.key_return:
            spec.pop('key_return')
        return spec

    def __post_init__(self) -> None:
        validate_resonance(self)
        if (isinstance(self.unison_motion, bool) or not isinstance(self.unison_motion, (int, float))
                or not 0 <= self.unison_motion <= 1
                or (self.unison_motion and self.register_model not in ('grand', 'balanced'))):
            raise ValueError('unison_motion requires grand or balanced and a value in [0,1]')
        if (isinstance(self.touch_voicing, bool) or not isinstance(self.touch_voicing, (int, float))
                or not 0 <= self.touch_voicing <= 1
                or (self.touch_voicing and self.register_model not in ('grand', 'balanced'))):
            raise ValueError('touch_voicing requires grand or balanced and a value in [0,1]')
        if (isinstance(self.felt_colour, bool) or not isinstance(self.felt_colour, (int, float))
                or not 0 <= self.felt_colour <= 1
                or (self.felt_colour and self.register_model not in ('grand', 'balanced'))):
            raise ValueError('felt_colour requires grand or balanced and a value in [0,1]')
        rates = self.fundamental_loss
        if (not isinstance(rates, (tuple, list)) or len(rates) != 2 or
                any(isinstance(x, bool) or not isinstance(x, (int, float)) or not -10 <= x <= 10 for x in rates)):
            raise ValueError('fundamental_loss needs two rates in [-10,10] dB/s')
        if any(rates) and self.register_model not in ('grand', 'balanced'):
            raise ValueError('fundamental_loss requires grand or balanced')
        object.__setattr__(self, 'fundamental_loss', tuple(map(float, rates)))
        if not isinstance(self.treble_unisons, (list, tuple)):
            raise ValueError('treble_unisons expects a sequence of rows')
        unisons = {}
        for row in self.treble_unisons:
            if (not isinstance(row, (tuple, list)) or len(row) != 4
                    or type(row[0]) is not int or not 89 <= row[0] <= 108 or row[0] in unisons
                    or any(type(v) not in (float, int) for v in row[1:])
                    or not 0 <= row[1] <= 8 or not 0 <= row[2] <= .5 or not -8 <= row[3] <= 8):
                raise ValueError('invalid treble_unisons key, detuning, share or loss')
            unisons[row[0]] = tuple(row)
        if unisons and self.register_model not in ('grand', 'balanced'):
            raise ValueError('treble_unisons requires grand or balanced')
        object.__setattr__(self, 'treble_unisons', tuple(sorted(unisons.values())))
        colour = np.asarray(self.colour_profile)
        if colour.shape != (0,) and (self.register_model not in ('grand', 'balanced') or colour.shape != (30, 3)
                                     or colour.dtype.kind not in 'iuf'
                                     or not np.all(np.abs(colour.astype(float)) <= 10)):
            raise ValueError('colour_profile needs a grand and 30 triples in [-10,10] dB')
        object.__setattr__(self, 'colour_profile', tuple(tuple(map(float, row)) for row in colour))
        balance = self.ring_balance
        if (not isinstance(balance, (tuple, list)) or len(balance) not in (0, 8) or
                any(isinstance(x, bool) or not isinstance(x, (int, float)) or not -6 <= x <= 6 for x in balance)):
            raise ValueError('ring_balance needs eight rates in [-6,6] dB/s or an empty tuple')
        if balance and self.register_model not in ('grand', 'balanced'):
            raise ValueError('ring_balance requires grand or balanced')
        object.__setattr__(self, 'ring_balance', tuple(map(float, balance)))
        if (isinstance(self.stretch_tuning, bool) or not isinstance(self.stretch_tuning, (int, float))
                or not 0 <= self.stretch_tuning <= 1):
            raise ValueError('stretch_tuning must be finite in [0,1]')
        if self.stretch_tuning and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('stretch_tuning requires a hammer piano')
        if self.register_model not in ('uniform', 'scaled', 'grand', 'balanced'):
            raise ValueError('register_model must be uniform, scaled, grand or balanced')
        if self.register_model != 'uniform' and self.model != 'hammer_damped':
            raise ValueError('graduated registers require hammer_damped piano')
        if (isinstance(self.grand_body, (bool, np.bool_)) or not isinstance(self.grand_body, (int, float))
                or not 0 <= self.grand_body <= 3.):
            raise ValueError('grand_body must be finite in [0,3]')
        if self.grand_body and self.model != 'hammer_damped':
            raise ValueError('grand_body requires hammer_damped piano')
        if (isinstance(self.board_bloom, bool) or not isinstance(self.board_bloom, (int, float))
                or not 0 <= self.board_bloom <= 1 or (self.board_bloom and not self.grand_body)):
            raise ValueError('board_bloom must be in [0,1] and needs grand_body')
        if (isinstance(self.treble_board, bool) or not isinstance(self.treble_board, (int, float))
                or not 0 <= self.treble_board <= 1 or (self.treble_board and not self.grand_body)):
            raise ValueError('treble_board must be in [0,1] and needs grand_body')
        if (type(self.frame_softness) not in (int, float) or not 0 <= self.frame_softness <= 1
                or (self.frame_softness and not self.grand_body)):
            raise ValueError('frame_softness must be in [0,1] and needs grand_body')
        from notes.engine.grand_stereo import pair_profile

        object.__setattr__(self, 'pair_profile', pair_profile(self.pair_profile))
        if (isinstance(self.stereo_width, bool) or not isinstance(self.stereo_width, (int, float))
                or not -1 <= self.stereo_width <= 1
                or (self.stereo_width and self.register_model not in ('grand', 'balanced'))):
            raise ValueError('stereo_width requires grand or balanced and a value in [-1,1]')
        if (isinstance(self.keyboard_spread, bool) or not isinstance(self.keyboard_spread, (int, float))
                or not 0 <= self.keyboard_spread <= 1 or (not self.stereo_width and self.keyboard_spread != 1.)):
            raise ValueError('keyboard_spread must be in [0,1] and needs stereo_width')
        if (self.ring_method not in ('direct', 'blocks')
                or (self.ring_method == 'blocks' and self.model not in ('hammer', 'hammer_damped'))):
            raise ValueError('ring_method must be direct, or blocks for a hammer piano')
        if self.damper_model not in ('legacy', 'felt', 'graded'):
            raise ValueError('damper_model must be legacy, felt or graded')
        if self.damper_model == 'graded' and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('graded damping requires a hammer model')
        if not isinstance(self.repeat_lift, bool):
            raise ValueError('repeat_lift must be boolean')
        object.__setattr__(self, 'key_return', key_return.control(self.key_return))
        object.__setattr__(self, 'restrike', restrike_strength(self.restrike))
        object.__setattr__(self, 'hammer_reset', restrike_strength(self.hammer_reset, 'hammer_reset'))
        if self.hammer_reset and self.damper_model != 'graded':
            raise ValueError('hammer_reset requires graded dampers')
        object.__setattr__(self, 'repeat_touch', restrike_strength(self.repeat_touch, 'repeat_touch'))
        if self.repeat_touch and self.damper_model != 'graded':
            raise ValueError('repeat_touch requires graded dampers')
        object.__setattr__(self, 'rapid_touch', restrike_strength(self.rapid_touch, 'rapid_touch'))
        if self.rapid_touch and self.damper_model != 'graded':
            raise ValueError('rapid_touch requires graded dampers')
        object.__setattr__(self, 'escapement', restrike_strength(self.escapement, 'escapement'))
        object.__setattr__(self, 'forte_reset', restrike_strength(self.forte_reset, 'forte_reset'))
        if self.forte_reset and self.damper_model != 'graded':
            raise ValueError('forte_reset requires graded dampers')
        object.__setattr__(self, 'felt_return', restrike_strength(self.felt_return, 'felt_return'))
        if self.felt_return and self.damper_model != 'graded':
            raise ValueError('felt_return requires graded dampers')
        object.__setattr__(self, 'pedal_contact', restrike_strength(self.pedal_contact, 'pedal_contact'))
        if self.pedal_contact and not self.felt_return:
            raise ValueError('pedal_contact requires felt_return')
        object.__setattr__(self, 'treble_catch', restrike_strength(self.treble_catch, 'treble_catch'))
        if self.treble_catch and self.damper_model != 'graded':
            raise ValueError('treble_catch requires graded dampers')
        if self.escapement and not self.rapid_touch:
            raise ValueError('escapement requires rapid_touch')
        object.__setattr__(self, 'repetition_damping', restrike_strength(self.repetition_damping, 'repetition_damping'))
        if (self.restrike or self.repetition_damping) and self.damper_model != 'graded':
            raise ValueError('restrike and repetition_damping require graded dampers')
        if self.undamped_from is not None and (
                type(self.undamped_from) is not int or not 0 <= self.undamped_from <= 127):
            raise ValueError('undamped_from must be a MIDI key or None')
        object.__setattr__(self, 'partial_gain_points', _partial_gain_points(self.partial_gain_points))
        object.__setattr__(self, 'unison_strings', _unison_strings(self.unison_strings))
        object.__setattr__(self, 'hammer_speed_points', _hammer_speed_points(self.hammer_speed_points))
        object.__setattr__(self, 'radiation_loss_scale', _radiation_loss_scale(self.radiation_loss_scale))
        object.__setattr__(self, 'string_scale', _piano_scale(self.string_scale))
        if self.string_scale and self.model != "hammer_damped":
            raise ValueError("string_scale requires hammer_damped piano")
        if self.model not in ("legacy", "soundboard", "hammer", "hammer_damped"):
            raise ValueError("model must be legacy, soundboard, hammer or hammer_damped")
        if self.partial_gain_points and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('partial_gain_points requires hammer or hammer_damped piano')
        if self.unison_strings is not None and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('unison_strings requires hammer or hammer_damped piano')
        if self.hammer_speed_points and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('hammer_speed_points requires hammer or hammer_damped piano')
        self._contact_controls(self.felt_stiffness_scale, self.contact_oversample, self.radiation_compensation)
        self._impact_settings(self.impact_gain, self.impact_decay, self.impact_color,
                              self.impact_velocity_power, self.impact_delay)
        if self.impact_gain and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('impact_gain requires contact piano')
        if ((self.felt_stiffness_scale != 1 or self.contact_oversample != 1)
                and self.model not in ('hammer', 'hammer_damped')):
            raise ValueError('felt_stiffness_scale/contact_oversample require contact piano')
        if self.radiation_compensation and self.model != 'hammer_damped':
            raise ValueError('radiation_compensation requires hammer_damped piano')
        if self.radiation_loss_scale != 1 and self.model != 'hammer_damped':
            raise ValueError('radiation_loss_scale requires hammer_damped piano')
        if not np.isfinite(self.attack_presence) or not 0 <= self.attack_presence <= 1:
            raise ValueError("attack_presence must be between 0 and 1")
        if not np.isfinite(self.hammer_mass_scale) or not 0.25 <= self.hammer_mass_scale <= 4:
            raise ValueError("hammer_mass_scale must be between 0.25 and 4")
        _positive(sustain=self.sustain, release=self.release)
        for name in ("brightness", "detune", "stiffness", "hammer", "level"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    def string_response(self, pitch: float) -> tuple[float, float, float]:
        """Effective stiffness, upper readout in dB and upper radiation loss."""
        if not np.isfinite(pitch):
            raise ValueError('string response requires finite pitch')
        if not self.string_scale:
            return self.stiffness, 0., 1.
        keys, stiffness, db, loss = np.asarray(self.string_scale).T
        index = int(np.searchsorted(keys, pitch))
        if index in (0, len(keys)) or keys[index] == pitch:
            return self.string_scale[min(index, len(keys)-1)][1:]
        return (float(np.exp(np.interp(pitch, keys, np.log(stiffness)))),
                float(np.interp(pitch, keys, db)), float(np.interp(pitch, keys, loss)))

    def release_time(self) -> float:
        tail = max(self.release, self.sustain)
        if self.impact_gain:
            tail = max(tail, impact_duration(self.impact_decay, self.impact_delay))
        return tail

    def release_time_for(self, params):
        length = self.release_time()
        if key_return.control(params.get('key_return', self.key_return)):
            length = max(length, key_return.LENGTH)
        return length

    @staticmethod
    def _free_ring(v: Voice) -> bool:
        undamped = v.params.get('undamped', False)
        if not isinstance(undamped, (bool, np.bool_)):
            raise ValueError('undamped must be boolean')
        return bool(v.params.get('pedal', False)) or bool(undamped)

    @staticmethod
    def _impact_settings(gain: float, decay: float, color: float, power: float, delay: float) -> None:
        _impact_controls(decay, color, power, delay)
        if not np.isfinite(gain) or not 0 <= gain <= 1:
            raise ValueError('impact_gain must be finite and in [0,1]')

    def _with_impact(self, wave: np.ndarray, v: Voice, ctx: RenderContext, rng: np.random.Generator,
                     controls: dict[str, float]) -> np.ndarray:
        if controls['gain'] == 0 or v.vel == 0:
            return self.level*wave
        n = max(len(wave), ctx.samples(impact_duration(controls['decay'], controls['delay'])))
        if n > ctx.samples(v.dur+self.release_time())+1:
            raise ValueError('impact tail exceeds configured release time; increase Piano sustain/release')
        impact = piano_impact(n, ctx.sr, v.vel, rng, decay=controls['decay'], color=controls['color'],
                              velocity_power=controls['power'], delay=controls['delay'])
        if n > len(wave):
            wave = np.pad(wave, (0, n-len(wave)))
        return self.level*(wave+controls['gain']*impact)

    @staticmethod
    def _contact_controls(felt: float, oversample: int, compensation: float) -> None:
        if not np.isfinite(felt) or not .25 <= felt <= 16:
            raise ValueError('felt_stiffness_scale must be between .25 and 16')
        if isinstance(oversample, bool) or not isinstance(oversample, int) or not 1 <= oversample <= 16:
            raise ValueError('contact_oversample must be an integer from 1 to 16')
        if not np.isfinite(compensation) or not 0 <= compensation <= 1:
            raise ValueError('radiation_compensation must be between 0 and 1')

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        action = key_return.control(v.params.get('key_return', self.key_return))
        y = self._strings(v, ctx, rng)
        if self.ring_balance:
            rate = np.interp(v.pitch, range(24, 109, 12), self.ring_balance)
            elapsed = np.clip(np.arange(len(y))/ctx.sr-.16, 0., 1.)
            y = y*10**(rate*elapsed/20)
        if action:
            return key_return.add_return(y, v, ctx, rng, self.level*action)
        return y

    def _strings(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        if not self._free_ring(v):
            if self.undamped_from is not None and v.pitch >= self.undamped_from and 'undamped' not in v.params:
                v = replace(v, damper_motion=((0., 1.),))
            if self.damper_model == 'graded':
                return render_graded(self._render_key, v, ctx, rng, limit=self.release_time(), release=self.release,
                                     felt_return=self.felt_return, pedal_contact=self.pedal_contact,
                                     treble_catch=self.treble_catch)
            if v.damper_motion or self.damper_model == 'felt':
                return render_release(self._render_key, v, ctx, rng, limit=self.release_time(),
                                      release=self.release, felt=self.damper_model == 'felt')
        return self._render_key(v, ctx, rng)

    def _render_key(self, v: Voice, ctx: RenderContext, rng: np.random.Generator, *, damping=None) -> np.ndarray:
        if self.stretch_tuning:
            from notes.engine.grand import tuning_ratio

            v = replace(v, freq=v.freq*tuning_ratio(v.pitch, self.stretch_tuning))
        points = _partial_gain_points(v.params.get('partial_gain_points', self.partial_gain_points))
        strings = _unison_strings(v.params.get('unison_strings', self.unison_strings))
        speeds = _hammer_speed_points(v.params.get('hammer_speed_points', self.hammer_speed_points))
        mass = self.hammer_mass_scale
        felt = self.felt_stiffness_scale
        if self.register_model != 'uniform':
            from notes.engine.grand import action

            key_mass, key_felt = action(v.pitch)
            if mass == 1.:
                mass = key_mass
            if felt == 1.:
                felt = key_felt
        felt = v.params.get('felt_stiffness_scale', felt)
        oversample = v.params.get('contact_oversample', self.contact_oversample)
        compensation = v.params.get('radiation_compensation', self.radiation_compensation)
        loss_scale = _radiation_loss_scale(v.params.get('radiation_loss_scale', self.radiation_loss_scale))
        self._contact_controls(felt, oversample, compensation)
        impact = {name: v.params.get(key, getattr(self, key)) for name, key in (
            ('gain', 'impact_gain'), ('decay', 'impact_decay'), ('color', 'impact_color'),
            ('power', 'impact_velocity_power'), ('delay', 'impact_delay'))}
        self._impact_settings(impact['gain'], impact['decay'], impact['color'], impact['power'], impact['delay'])
        if impact['gain'] and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('impact_gain requires contact piano')
        if (felt != 1 or oversample != 1) and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('felt_stiffness_scale/contact_oversample require contact piano')
        if compensation and self.model != 'hammer_damped':
            raise ValueError('radiation_compensation requires hammer_damped piano')
        if loss_scale != 1 and self.model != 'hammer_damped':
            raise ValueError('radiation_loss_scale requires hammer_damped piano')
        if points and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('partial_gain_points requires hammer or hammer_damped piano')
        if strings is not None and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('unison_strings requires hammer or hammer_damped piano')
        if (speeds or v.params.get('hammer_speed') is not None) and self.model not in ('hammer', 'hammer_damped'):
            raise ValueError('hammer_speed requires hammer or hammer_damped piano')
        if self.model in ("hammer", "hammer_damped"):
            from notes.engine.hammer import struck_string

            pedal = self._free_ring(v)
            tail = max(self.release, self.sustain) if pedal else self.release
            n = ctx.samples(v.dur + tail)
            stiffness, upper_db, upper_loss = self.string_response(v.pitch)
            if "stiffness" in v.params:
                try:
                    stiffness = float(v.params["stiffness"])
                except (TypeError, ValueError) as error:
                    raise ValueError("per-note stiffness must be finite and nonnegative") from error
                if not np.isfinite(stiffness) or stiffness < 0:
                    raise ValueError("per-note stiffness must be finite and nonnegative")
            readout_options = {'partial_gain_points': points} if points else {}
            if damping is not None:
                readout_options['_damping'] = damping
            if self.restrike and isinstance(v, PianoVoice):
                readout_options['_strike'] = v.strike
            if strings is not None:
                readout_options['unison_strings'] = strings
            if 'hammer_speed' in v.params:
                if v.params['hammer_speed'] is not None:
                    readout_options['hammer_speed'] = v.params['hammer_speed']
            elif speeds:
                readout_options['hammer_speed'] = float(np.interp(v.vel, *np.asarray(speeds).T))
            travel = 1.
            if ((self.hammer_reset or self.repeat_touch or self.rapid_touch or self.forte_reset)
                    and isinstance(v, PianoVoice)
                    and v.strike and 'hammer_speed' not in v.params):
                travel = v.strike.travel
                if travel != 1.:
                    speed = readout_options.get('hammer_speed', .6 + 3.4*v.vel)
                    if speed > 0. and travel > 1.:
                        travel = min(travel, 4./speed)
                    readout_options['hammer_speed'] = speed*travel
            if felt != 1:
                readout_options['felt_stiffness_scale'] = felt
            if oversample != 1:
                readout_options['contact_oversample'] = oversample
            if compensation:
                readout_options['radiation_compensation'] = compensation
            if loss_scale != 1:
                readout_options['radiation_loss_scale'] = loss_scale
            if upper_db:
                readout_options['upper_db'] = upper_db
            if upper_loss != 1.:
                readout_options['upper_loss'] = upper_loss
            if self.ring_method == 'blocks':
                readout_options['ring_method'] = self.ring_method
            if self.register_model in ('grand', 'balanced'):
                readout_options['grand_key'] = v.pitch
                readout_options['unison_motion'] = self.unison_motion
                readout_options['touch_voicing'] = self.touch_voicing
                readout_options['felt_colour'] = self.felt_colour
                if self.colour_profile and v.pitch < 75:
                    from notes.engine.grand import colour_offsets

                    readout_options['colour_db'] = colour_offsets(self.colour_profile, v.pitch, v.vel)
                if any(self.fundamental_loss):
                    from notes.engine.grand import fundamental_loss

                    readout_options['fundamental_db'] = fundamental_loss(v.pitch, self.fundamental_loss)
                if self.treble_unisons and strings is None:
                    for key, cents, share, loss in self.treble_unisons:
                        if key == v.pitch:
                            readout_options['_treble_pair'] = (cents, share)
                            rate = readout_options.get('fundamental_db', 0.) + loss
                            readout_options['fundamental_db'] = min(10., max(-10., rate))
                            break
                readout_options['balanced'] = self.register_model == 'balanced'
            y = struck_string(v.freq, n, ctx.sr, v.vel, brightness=self.brightness,
                              stiffness=stiffness, sustain=self.sustain, detune=self.detune,
                              radiation=self.model == "hammer_damped", attack_presence=self.attack_presence,
                              hammer_mass_scale=v.params.get("hammer_mass_scale", mass),
                              **readout_options)
            if self.grand_body and readout_options.get('hammer_speed') != 0.:
                from notes.engine.grand_body import soundboard

                y += self.grand_body*travel*soundboard(n, ctx.sr, v.pitch, v.vel, rng,
                                                     bloom=self.board_bloom, treble_board=self.treble_board,
                                                     frame_softness=self.frame_softness)
            if self.register_model == 'balanced':
                from notes.engine.grand import build_up

                build_up(y, ctx.sr, v.pitch)
            if not pedal:
                y *= adsr(ctx.samples(v.dur), n, ctx.sr, 0.001, 0.01, 1, self.release)
            count = min(n, ctx.samples(0.01))
            if count:
                y[-count:] *= np.linspace(1, 0, count)
            return self._with_impact(y, v, ctx, rng, impact)
        if self.model == "soundboard":
            return self._soundboard(v, ctx, rng)
        pedal = self._free_ring(v)
        tail = self.release_time() if pedal else self.release
        n = ctx.samples(v.dur + tail)
        t = np.arange(n) / ctx.sr
        y = np.zeros(n)
        tau = self.sustain * (220 / v.freq) ** 0.3 / np.log(1000)
        hardness = max(0.1, self.brightness * (0.25 + 0.75 * v.vel))
        strings = 1 if v.pitch < 33 else (2 if v.pitch < 52 else 3)
        for cents in np.linspace(-self.detune, self.detune, strings) if strings > 1 else [0.0]:
            f0 = v.freq * 2 ** (cents / 1200)
            for k in range(1, min(65, int(ctx.sr * 0.47 / f0) + 1)):
                freq = f0 * k * np.sqrt((1 + self.stiffness * k * k) / (1 + self.stiffness))
                if freq >= ctx.sr * 0.47:
                    break
                amp = np.exp(-(k - 1) / (2 + 13 * hardness)) / k ** 0.85
                decay = np.exp(-t * (1 + 0.16 * (k - 1) ** 1.3) / tau)
                y += amp * decay * np.sin(2 * np.pi * freq * t) / strings
        y *= 1 - np.exp(-t / 0.0015)
        noise = filt(rng.normal(size=n), "lowpass", min(3500, ctx.sr * 0.4), ctx.sr, 0.7)
        y += self.hammer * v.vel * noise * np.exp(-t / 0.009) * (1 - np.exp(-t / 0.0005))
        if not pedal:
            y *= adsr(ctx.samples(v.dur), n, ctx.sr, 0.001, 0.01, 1, self.release)
        if n:
            y[-min(n, ctx.samples(0.01)):] *= np.linspace(1, 0, min(n, ctx.samples(0.01)))
        return self.level * vel_gain(v.vel) * y


    def _soundboard(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        """Designed modal variant: hammer-position comb, two-stage partial decay,
        slightly unequal unison strings and a resonant bridge response.
        """
        pedal = self._free_ring(v)
        tail = self.release_time() if pedal else self.release
        n = ctx.samples(v.dur + tail)
        t = np.arange(n) / ctx.sr
        y = np.zeros(n)
        hardness = max(0.08, self.brightness * (0.2 + 0.8 * v.vel))
        strings = 1 if v.pitch < 33 else (2 if v.pitch < 52 else 3)
        offsets = np.linspace(-self.detune, self.detune, strings) if strings > 1 else [0.0]
        stiffness = self.stiffness * (1 + 0.6 * abs(v.pitch - 60) / 24)
        for index, cents in enumerate(offsets):
            f0 = v.freq * 2 ** (cents / 1200)
            # A few samples between strings, rather than phase-identical oscillators.
            lag = index * 0.00013
            age = np.maximum(t - lag, 0)
            for k in range(1, min(97, int(ctx.sr * 0.46 / f0) + 1)):
                hz = f0 * k * np.sqrt((1 + stiffness * k * k) / (1 + stiffness))
                if hz >= ctx.sr * 0.46:
                    break
                # Fixed hammer position creates uneven partial strengths and missing modes.
                strike = np.sin(np.pi * k * 0.137) / np.sin(np.pi * 0.137)
                felt = np.exp(-(hz / (1600 + 6500 * hardness)) ** 1.4)
                amplitude = strike * felt / k ** 0.72
                amplitude *= 1 + 0.06 * np.sin(k * 2.17 + index)
                # Upper partials persist instead of collapsing to the fundamental.
                t60 = self.sustain * (220 / v.freq) ** 0.28 / (1 + 0.055 * (k - 1) ** 1.15)
                prompt = np.exp(-np.log(1000) * age / (0.24 * t60))
                after = np.exp(-np.log(1000) * age / t60)
                envelope = (0.65 * prompt + 0.35 * after) * (1 - np.exp(-age / 0.0018))
                y += amplitude * envelope * np.sin(2 * np.pi * hz * age) / strings
        # Short fixed bridge resonances colour the entire string, including its attack.
        dry = y.copy()
        for hz, q, gain in ((180, 1.0, 1.4), (520, 1.3, -2.0), (2600, 0.8, 2.5)):
            if hz < ctx.sr * 0.45:
                y = filt(y, "peak", hz, ctx.sr, q, gain)
        y = 0.85 * y + 0.15 * dry
        noise = filt(rng.normal(size=n), "lowpass", min(5500, ctx.sr * 0.4), ctx.sr, 0.7)
        y += self.hammer * noise * np.exp(-t / 0.012) * (1 - np.exp(-t / 0.001))
        if not pedal:
            y *= adsr(ctx.samples(v.dur), n, ctx.sr, 0.001, 0.01, 1, self.release)
        count = min(n, ctx.samples(0.01))
        if count:
            y[-count:] *= np.linspace(1, 0, count)
        return self.level * 0.55 * vel_gain(v.vel) * y


@register_instrument("bowed_string")
@dataclass(frozen=True, kw_only=True)
class BowedString(Instrument):
    """Sustained harmonic bow source shaped by fixed body resonances.

    A procedural approximation, not a nonlinear bow/string simulation.
    pressure controls upper harmonics; bow_noise the friction component. Both
    accept finite nonnegative per-note overrides with the same names. These are
    spectral/noise controls, not measured bow force or an inferred dynamic mark.
    Optional bow_noise_seed (also per note) selects only the noise realization,
    preserving pitch, amplitude modulation and the caller's random stream. None
    keeps the original shared random stream, including its exact draw order.
    bow_noise_highpass/lowpass optionally set noise-only biquad corners in Hz,
    also per note. None keeps the body-scaled highpass or disables the lowpass.
    Explicit corners must be >=10 Hz and <=.45 of the rendering sample rate.
    Optional partial_gain_points rows contain seconds followed by linear gains
    for harmonics 1..H (H<=80). Gains in [0,16] interpolate and hold at endpoints,
    before the common envelope and body_eq. Unspecified harmonics keep gain 1;
    the noise, frequencies and random stream are untouched. Empty keeps the old
    source. Notes may override or disable a configured curve with an empty list.
    Per-note legato=True shortens attack; vibrato/bends/pitch_points are supported.
    vibrato_profile triples give position within the held stroke, depth factor
    and speed factor. A profile replaces the default fade and delay. An explicit
    vibrato_delay in seconds precedes the profile. Empty restores legacy vibrato.
    Music.slur() shares a continuous bow across adjacent notes. The internal
    bow_points path holds (time, semitones, velocity) triples. On a continuous
    bow the body follows instantaneous pitch and high partials fade near Nyquist.
    bow_response holds (MIDI pitch, velocity, H1 dB, ..., Hn dB) corrections.
    Interpolation follows the finger and bow during slurs. Corrections fade out
    four semitones beyond the table. They multiply any partial_gain_points.
    bow_dynamics rows are (fraction of the stroke, relative dB), with per-note
    overrides and empty reset. They span an entire slur including tempo changes.
    bow_tilt is the extra dB/octave per dB of the envelope. Harmonic power
    is preserved before applying the level change. bow_noise_response reduces
    relative friction noise by that many dB per dB of increase. Both sensitivities
    accept per-note values in 0..1. Set both to zero for gain alone. Neither
    changes the sound without a dynamics curve.
    finger_drift (0..1) moves the vibrato centre slowly with finger depth.
    quiet_finger (0..1, also per note) blends toward a lightly stopped
    string with irregular pitch movement and little periodic vibrato.
    finger_smoothing (0..1) attenuates fast and periodic components
    of quiet_finger without changing the slower excursions.
    bow_swell (0..1) adds separate slow level changes along the stroke.
    bow_colour is a separate curve of (stroke fraction, dB per octave)
    points. Its slope adds to bow_tilt without changing the level curve.
    bow_edge and bow_air are relative dB curves for the mixed harmonics
    and friction from 3.5 to 7 kHz and above 7 kHz respectively.
    vibrato_wander (0..1, also per note) varies cycle length smoothly
    around the requested rate without changing the depth envelope.
    shift_vibrato (0..1) eases vibrato depth around finger changes in
    a slur. Repeated pitches and known string crossings are unaffected.
    open_vibrato scales finger vibrato on an open string (0..1, default 1).
    Select Violin.concert or an explicit/auto cello string to resolve it.
    Neutral cello fingerings leave the depth unchanged.
    open_tuning is four offsets in cents, low string first (GDAE or CGDA).
    Only open notes follow these offsets. Stopped notes keep score tuning.
    vibrato_colour (0..1) lets partial levels follow the finger motion
    through frequency-dependent body resonances, also per note.
    A tuple instead gives signed dB slopes per ten cents for H1 onward.
    Unspecified partials keep their existing motion.
    bow_fluctuation (0..1, also per note) adds partially correlated
    level variation to the first 24 partials independently of pitch.
    bow_variation rows (MIDI pitch, H1, H2, ...) scale the random
    level motion of each partial in dB, leaving pitch and bow speed alone.
    Alternatively bow_variation_layers accepts (velocity, table) pairs,
    blending those pitch tables as the written velocity changes in a slur.
    bow_texture from 0 to 1 adds irregular pressure, intonation and
    partial motion. The controls run continuously across connected notes.
    Optional body_eq is a tuple of (frequency_Hz, Q, gain_dB) peaking filters,
    overridden per note with the same parameter. Frequencies are absolute, not
    scaled by body_size. Empty preserves the original renderer. This is effective
    output coloration, not an identified mechanical body. The release must cover
    the filters' estimated decay; expression gain is applied afterward by the mixer.
    """

    program: int | None = 40
    body_size: float = 1.0
    pressure: float = 0.55
    bow_noise: float = 0.025
    bow_noise_seed: int | None = None
    bow_response: tuple[tuple[float, ...], ...] = ()
    bow_dynamics: tuple[tuple[float, float], ...] = ()
    bow_tilt: float = .14
    bow_noise_response: float = .45
    bow_texture: float = 0.
    bow_noise_highpass: float | None = None
    bow_noise_lowpass: float | None = None
    attack: float = 0.12
    release: float = 0.18
    vibrato: float = 0.12
    vibrato_rate: float = 5.3
    vibrato_profile: tuple[tuple[float, float, float], ...] = ()
    vibrato_wander: float = 0.
    vibrato_colour: float | tuple[float, ...] = 0.
    level: float = 0.32
    body_eq: tuple[tuple[float, float, float], ...] = ()
    partial_gain_points: tuple[tuple[float, ...], ...] = ()

    bow_fluctuation: float = field(default=0., kw_only=True)
    # Relative dB by harmonic, applied alongside the pitch-dependent response.
    bow_balance: tuple[float, ...] = field(default=(), kw_only=True)
    # (Hz, dB) on a log-frequency axis, including vibrato and slides.
    body_curve: tuple[tuple[float, float], ...] = field(default=(), kw_only=True)
    # Optional MIDI pitches where body_curve starts and finishes fading in.
    body_curve_fade: tuple[float, ...] = field(default=(), kw_only=True)
    bow_variation: tuple[tuple[float, ...], ...] = field(default=(), kw_only=True)
    bow_variation_layers: tuple = field(default=(), kw_only=True)
    finger_drift: float = field(default=0., kw_only=True)
    quiet_finger: float = field(default=0., kw_only=True)
    finger_smoothing: float = field(default=0., kw_only=True)
    bow_swell: float = field(default=0., kw_only=True)
    bow_colour: tuple[tuple[float, float], ...] = field(default=(), kw_only=True)
    bow_edge: tuple[tuple[float, float], ...] = field(default=(), kw_only=True)
    bow_air: tuple[tuple[float, float], ...] = field(default=(), kw_only=True)
    shift_vibrato: float = field(default=0., kw_only=True)
    open_vibrato: float = field(default=1., kw_only=True)
    open_tuning: tuple[float, ...] = field(default=(), kw_only=True)
    body_phase: tuple = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'body_eq', _body_eq_bands(self.body_eq))
        object.__setattr__(self, 'body_phase', bow_texture.phase_section(self.body_phase))
        object.__setattr__(self, 'partial_gain_points', _partial_gain_points(self.partial_gain_points))
        self._validate_noise_seed(self.bow_noise_seed)
        object.__setattr__(self, 'bow_fluctuation', bow_sensitivity('bow_fluctuation', self.bow_fluctuation))
        balance = self.bow_balance
        if not isinstance(balance, (list, tuple)) or len(balance) > 27 or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
            or not -12. <= v <= 12. for v in balance
        ):
            raise ValueError("bow_balance needs up to 27 harmonic gains in [-12,12] dB")
        object.__setattr__(self, 'bow_balance', tuple(map(float, balance)) if any(balance) else ())
        if not isinstance(self.body_curve, (tuple, list)) or len(self.body_curve) > 96:
            raise ValueError("body_curve needs up to 96 frequency and gain pairs")
        curve = []
        for pair in self.body_curve:
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2 or any(
                isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
                for x in pair
            ) or not 1. <= pair[0] <= 96000. or not -12. <= pair[1] <= 12.
                    or (curve and pair[0] <= curve[-1][0])):
                raise ValueError("body_curve needs increasing frequencies in Hz and gains in [-12,12] dB")
            curve.append(tuple(map(float, pair)))
        if curve and (curve[0][1] or curve[-1][1]):
            raise ValueError("body_curve needs zero gain at both boundaries")
        object.__setattr__(self, 'body_curve', tuple(curve) if any(db for _, db in curve) else ())
        fade = self.body_curve_fade
        if not isinstance(fade, (tuple, list)) or (len(fade) and (
                len(fade) != 2 or not self.body_curve or any(type(p) not in (int, float) for p in fade)
                or not 0 <= fade[0] < fade[1] <= 127)):
            raise ValueError("body_curve_fade requires a body_curve and two increasing MIDI pitches")
        object.__setattr__(self, 'body_curve_fade', tuple(map(float, fade)))
        for key in ('finger_drift', 'quiet_finger', 'finger_smoothing', 'bow_swell'):
            object.__setattr__(self, key, bow_sensitivity(key, getattr(self, key)))
        object.__setattr__(self, 'shift_vibrato', bow_sensitivity('shift_vibrato', self.shift_vibrato))
        object.__setattr__(self, 'open_vibrato', bow_sensitivity('open_vibrato', self.open_vibrato))
        if (not isinstance(self.open_tuning, (tuple, list)) or len(self.open_tuning) not in (0, 4)
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                       or not -50. <= v <= 50. for v in self.open_tuning)):
            raise ValueError('open_tuning requires four offsets in cents from -50 to 50')
        object.__setattr__(self, 'open_tuning', tuple(map(float, self.open_tuning)) if any(self.open_tuning) else ())
        object.__setattr__(self, 'bow_response', bow_response(self.bow_response))
        object.__setattr__(self, 'bow_variation', bow_variation(self.bow_variation))
        object.__setattr__(self, 'bow_variation_layers', variation_layers(self.bow_variation_layers))
        if self.bow_variation_layers and self.bow_variation:
            raise ValueError('choose bow_variation_layers or bow_variation')
        object.__setattr__(self, 'bow_dynamics', bow_dynamics_points(self.bow_dynamics))
        object.__setattr__(self, 'bow_colour', self._colour_points(self.bow_colour))
        for key in ('bow_edge', 'bow_air'):
            object.__setattr__(self, key, bow_dynamics_points(getattr(self, key)))
        for key in ('bow_tilt', 'bow_noise_response', 'bow_texture', 'vibrato_wander'):
            object.__setattr__(self, key, bow_sensitivity(key, getattr(self, key)))
        object.__setattr__(self, 'vibrato_colour', colour_control(self.vibrato_colour))
        object.__setattr__(self, 'vibrato_profile', vibrato_profile(self.vibrato_profile))
        for name in ('bow_noise_highpass', 'bow_noise_lowpass'):
            object.__setattr__(self, name, self._noise_corner(name, getattr(self, name)))
        _positive(body_size=self.body_size, attack=self.attack, release=self.release,
                  vibrato_rate=self.vibrato_rate)
        for name in ("pressure", "bow_noise", "vibrato", "level"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    def to_spec(self):
        spec = super().to_spec()
        if not self.bow_colour:
            spec.pop('bow_colour')
        if not self.bow_texture:
            spec.pop('bow_texture')
        if not self.vibrato_wander:
            spec.pop('vibrato_wander')
        if not self.bow_fluctuation:
            spec.pop('bow_fluctuation')
        if not self.bow_balance:
            spec.pop('bow_balance')
        if not self.body_curve:
            spec.pop('body_curve')
        if not self.body_curve_fade:
            spec.pop('body_curve_fade')
        if not self.bow_variation:
            spec.pop('bow_variation')
        if not self.bow_variation_layers:
            spec.pop('bow_variation_layers')
        for key in ('finger_drift', 'quiet_finger', 'finger_smoothing', 'bow_swell', 'bow_edge', 'bow_air'):
            if not getattr(self, key):
                spec.pop(key)
        if not self.shift_vibrato:
            spec.pop('shift_vibrato')
        if self.open_vibrato == 1.:
            spec.pop('open_vibrato')
        if not self.open_tuning:
            spec.pop('open_tuning')
        if not self.body_phase:
            spec.pop('body_phase')
        if not self.vibrato_colour:
            spec.pop('vibrato_colour')
        return spec

    @staticmethod
    def _validate_noise_seed(seed: int | None) -> None:
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**64):
            raise ValueError('bow_noise_seed must be an unsigned 64-bit integer or None')

    @staticmethod
    def _noise_corner(name: str, value: float | None, sr: int | None = None) -> float | None:
        if value is None:
            return None
        try:
            corner = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f'{name} must be a finite corner >=10 Hz or None') from error
        if not np.isfinite(corner) or corner < 10 or (sr is not None and corner > .45*sr):
            raise ValueError(f'{name} must be >=10 Hz and <=.45 of the sample rate')
        return corner

    def release_time(self) -> float:
        return self.release

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        body_eq = _body_eq_bands(v.params.get('body_eq', self.body_eq))
        points = _partial_gain_points(v.params.get('partial_gain_points', self.partial_gain_points))
        partial_points = np.asarray(points) if points else None
        noise_seed = v.params.get('bow_noise_seed', self.bow_noise_seed)
        self._validate_noise_seed(noise_seed)
        corners = {name: self._noise_corner(name, v.params.get(name, getattr(self, name)), ctx.sr)
                   for name in ('bow_noise_highpass', 'bow_noise_lowpass')}
        controls = {}
        for name in ('pressure', 'bow_noise'):
            try:
                value = float(v.params[name]) if name in v.params else getattr(self, name)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{name} must be finite and nonnegative') from exc
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
            controls[name] = value
        release = self.release_time_for(v.params)
        n = ctx.samples(v.dur) + ctx.samples(release)
        t = np.arange(n) / ctx.sr
        colour_points = (self._colour_points(v.params['bow_colour']) if 'bow_colour' in v.params
                         else self.bow_colour)
        tilt_curve = bow_levels(colour_points, t, v.dur)
        dynamics = (bow_dynamics_points(v.params['bow_dynamics']) if 'bow_dynamics' in v.params
                    else self.bow_dynamics)
        db = bow_levels(dynamics, t, v.dur)
        tilt = bow_sensitivity('bow_tilt', v.params.get('bow_tilt', self.bow_tilt))
        friction = bow_sensitivity('bow_noise_response', v.params.get('bow_noise_response', self.bow_noise_response))
        string_gain = None
        tables = {}
        if isinstance(self, Violin) and self.string_responses and 'bow_response' not in v.params:
            tables = dict(self.string_responses)
        if isinstance(self, Cello):
            if self.string_responses and 'bow_response' not in v.params:
                tables = dict(self.string_responses)
            string_gain = cello_contact.string_gains(v, self.cello_string, t, self.position_colour,
                                                     relative=self.relative_strings, calibrated=tables)
        use_tilt = db is not None and tilt > 0
        if tilt_curve is not None:
            tilt_curve = tilt_curve + db*tilt if use_tilt else tilt_curve
            use_tilt = True
        presence = self.bridge_presence if isinstance(self, Cello) else 0.
        upper = self.upper_resonance if isinstance(self, Cello) else 0.
        use_body = bool(self.body_curve or presence or upper)
        shape = use_tilt or string_gain is not None or bool(self.bow_balance or use_body)
        if shape:
            original_power = np.zeros(n)
            tilted_power = np.zeros(n)
        params = {"vibrato": self.vibrato, "vibrato_rate": self.vibrato_rate, **v.params}
        profile = (vibrato_profile(v.params['vibrato_profile']) if 'vibrato_profile' in v.params
                   else self.vibrato_profile)
        wander = bow_sensitivity('vibrato_wander', v.params.get('vibrato_wander', self.vibrato_wander))
        drift = bow_sensitivity('finger_drift', v.params.get('finger_drift', self.finger_drift))
        quiet = bow_sensitivity('quiet_finger', v.params.get('quiet_finger', self.quiet_finger))
        smoothing = bow_sensitivity('finger_smoothing', v.params.get('finger_smoothing', self.finger_smoothing))
        swell = bow_sensitivity('bow_swell', v.params.get('bow_swell', self.bow_swell))
        if swell:
            swell_db = .8*swell*slow_excursion(t, rng, 'bow-swell')
        shift = bow_sensitivity('shift_vibrato', v.params.get('shift_vibrato', self.shift_vibrato))
        ease = shift and 'bow_points' in v.params
        open_depth = bow_sensitivity('open_vibrato', v.params.get('open_vibrato', self.open_vibrato))
        colour = colour_control(v.params.get('vibrato_colour', self.vibrato_colour))
        colour_count = len(colour) if isinstance(colour, tuple) else 27
        motion = None
        if profile or wander or drift or quiet:
            depth = float(params.pop('vibrato'))
        curve = pitch_curve(params, n, ctx.sr, rng=rng)
        if profile or wander or drift or quiet:
            motion = bowed_vibrato(profile, t, v.dur, depth, float(params['vibrato_rate']),
                                    float(params.get('vibrato_delay', 0. if profile else .2)),
                                    wander=wander, drift=drift, quiet=quiet, smoothing=smoothing, rng=rng)
            curve = motion if curve is None else curve+motion
        elif colour or ease or open_depth != 1.:
            motion = pitch_curve({key: params[key] for key in ('vibrato', 'vibrato_rate', 'vibrato_delay')
                                  if key in params}, n, ctx.sr)
        moving = 'bow_points' in v.params
        turns = v.params.get('_bow_turns', ())
        damping = bow_sensitivity('bow_turn_damping', v.params.get('bow_turn_damping', 0.))
        if turns:
            if not moving:
                raise ValueError('bow turns require a connected phrase')
            drive, ring, rub = turn_curves(turns, t)
            changes = np.flatnonzero(ring)
        touch = v.vel
        if moving:
            offsets, touch = bow_curves(v.params['bow_points'], t)
        if self.open_tuning or ((ease or open_depth != 1.) and motion is not None):
            strings = None
            if isinstance(self, Violin) and self.violin_model == 'concert':
                strings = violin_bridge.string_path(v, self.violin_string)
                opens = [violin_bridge.OPEN[i] for i in strings]
                tuning = dict(zip(violin_bridge.OPEN, self.open_tuning, strict=False))
            elif isinstance(self, Cello):
                strings = cello_contact.string_path(v, self.cello_string)
                opens = [cello_contact.OPEN_PITCH.get(name) for name in strings]
                tuning = dict(zip(cello_contact.OPEN_PITCH.values(), self.open_tuning, strict=False))
            if self.open_tuning and strings is not None:
                # Interpolate offsets, not MIDI pitches. This also handles a
                # same-pitch move from a stopped note to an open string.
                if moving:
                    knots = [(at, tuning[key]/100. if v.pitch+step == key else 0., vel)
                             for (at, step, vel), key in zip(v.params['bow_points'], opens, strict=True)]
                    curve = curve + bow_curves(knots, t)[0]
                elif v.pitch == opens[0]:
                    offset = tuning[opens[0]]/100.
                    curve = np.full(n, offset) if curve is None else curve+offset
        if (ease or open_depth != 1.) and motion is not None:
            weights = 1.
            depths = None
            if open_depth != 1. and strings is not None:
                # Interpolate at written knots, independently of pitch drift.
                if moving:
                    flags = [(at, open_depth if v.pitch+step == key else 1., vel)
                             for (at, step, vel), key in zip(v.params['bow_points'], opens, strict=True)]
                    depths = [row[1] for row in flags]
                    weights = bow_curves(flags, t)[0]
                elif v.pitch == opens[0]:
                    weights = open_depth
            if ease:
                weights = weights*shift_envelope(t, v.params['bow_points'], shift, strings, depths)
            curve = curve + motion*(weights-1.)
            motion = motion*weights
        if moving:
            curve = offsets if curve is None else curve+offsets
        freq = np.full(n, v.freq) if curve is None else v.freq * 2 ** (curve / 12)
        coloured = colour and motion is not None and np.any(motion)
        if coloured:
            # Keep shifts between notes in the centre trajectory, so
            # a slide cannot be mistaken for an enormous vibrato.
            knots = np.unique(np.r_[np.arange(0, n, max(1, ctx.samples(.001))), n-1])
            centre = freq[knots] * np.exp2(-motion[knots]/12.)
            finger = motion[knots]
        attack = 0.025 if v.params.get("legato", False) else self.attack
        if isinstance(self, Violin) and self.attack_times and not v.params.get("legato"):
            # A slur has one bow entry. Later finger accents change pressure
            # but must not restart or retime the initial capture.
            attack = float(np.interp(v.vel, *np.asarray(self.attack_times).T))
        texture = bow_sensitivity('bow_texture', v.params.get('bow_texture', self.bow_texture))
        chamber = isinstance(self, Cello) and self.cello_model == 'chamber' and n > 0
        if chamber:
            string_power = np.zeros(n)
        stroke = None
        bridge = None
        phase_motion = None
        if isinstance(self, Violin) and self.violin_model == 'concert' and n:
            if not np.isfinite(freq).all() or np.any(freq <= 0):
                raise ValueError('invalid frequency on violin')
            grain = bow_sensitivity('bow_grain', v.params.get('bow_grain', self.bow_grain))
            texture *= grain
            # The bridge's draw count varies with the phrase duration.
            # Set up both motion sources before evaluating the bridge.
            if self.partial_phase:
                phase_axis, phase_motion = violin_bridge.phase_motion(t, self.partial_phase, rng)
            if texture:
                texture_rng = np.random.default_rng(rng.integers(0, 2**63))
            capture = bow_sensitivity('bow_capture', v.params.get('bow_capture', self.bow_capture))
            rosin = bow_sensitivity('rosin_balance', v.params.get('rosin_balance', self.rosin_balance))
            bridge = violin_bridge.bridge(v, self.violin_string, t, ctx.sr, freq, touch, grain, attack, rng,
                                           self.violin_color, capture=0. if v.params.get('legato') else capture,
                                           rosin=rosin)
            freq *= np.exp2((1.-.19*texture)*np.interp(t, bridge.t, bridge.drift) / 1200.)
        if texture and n:
            if not np.isfinite(freq).all() or np.any(freq <= 0):
                raise ValueError('invalid frequency on textured bow')
            stroke = bow_texture.variations(t, freq, touch, texture, texture_rng if bridge is not None else rng,
                                            cello=isinstance(self, Cello), concert=bridge is not None,
                                            color=getattr(self,'violin_color',0.),
                                            detail=getattr(self,'bow_detail',0.))
            freq *= np.exp2(np.interp(t, stroke.time, stroke.pitch)/1200.)
        ending = v.params.get('bow_end')
        violin_lift = 0.
        if bridge is not None and n and self.bow_release:
            last_pitch = v.pitch+offsets[-1] if moving else v.pitch
            violin_lift = self.bow_release*np.clip((last_pitch-69.)/5., 0., 1.)
        if violin_lift:
            lift_start = ctx.samples(v.dur)
            final_touch = touch[-1] if moving else v.vel
            age = violin_bridge.release_clock(t[lift_start:], lift_start/ctx.sr, release)
            upper_tail, low_tail = violin_bridge.release_gains(age, final_touch, violin_lift)
        amount = (1. if ending else self.bow_release) if isinstance(self, Cello) else 0.
        lifting = amount and n and ctx.samples(v.dur)
        if lifting:
            from notes.engine.cello_release import lift

            end = min(ctx.samples(v.dur), n-1)
            final = float(freq[end])
            tail = lift(t, t[end], release, final, amount, ring=ending == "ring")
            # Stop adding finger vibrato to the freely ringing tail.
            freq[end:] += amount * (final-freq[end:])
            if coloured:
                releasing = knots >= end
                finger[releasing] += amount * (motion[end]-finger[releasing])
        rows = bow_response(v.params['bow_response']) if 'bow_response' in v.params else self.bow_response
        if (rows or tables) and n:
            # Interpolate controls at 1 ms intervals, leaving audio phase at full rate.
            grid = np.unique(np.r_[np.arange(0, n, max(1, ctx.samples(.001))), n-1])
            pitches = v.pitch + (curve[grid] if curve is not None else np.zeros(len(grid)))
            velocities = touch[grid] if moving else np.full(len(grid), touch)
            if tables and isinstance(self, Violin):
                names = violin_bridge.response_names(v, self.violin_string, tables)
                gains = string_response_path(v, names, tables, rows, t[grid], pitches, velocities)
            elif tables:
                gains = cello_contact.response_path(v, self.cello_string, tables, rows, t[grid], pitches, velocities)
            else:
                gains = response_gains(rows, pitches, velocities)
        phase = np.concatenate(([0.0], np.cumsum(freq[:-1] / ctx.sr)))[:n]
        y = np.zeros(n)
        onset = self.bow_onset if isinstance(self, Cello) and n and not v.params.get("legato") else 0.
        if onset:
            # One excitation per bow, shared across the pitches in a slur.
            # Freeze the build-up at note-off so the release never swells.
            duration = ctx.samples(v.dur) / ctx.sr
            scale = min(max(attack, .001), max(.015, duration * .42)) / .16
            u = np.minimum(t, duration) / scale
            bite = onset * np.exp(-u / .066)
        if moving:
            if not np.isfinite(freq).all() or np.any(freq <= 0):
                raise ValueError('invalid frequency on continuous bow')
            bound = float(np.min(freq, initial=v.freq))
        else:
            bound = max(v.freq, float(np.max(freq, initial=v.freq)))
        count = bridge.gain.shape[1] if bridge is not None else min(80, int(ctx.sr * 0.47 / bound))
        if use_body and n:
            if self.body_curve:
                body_hz, body_db = np.asarray(self.body_curve).T
                body_axis = np.log2(body_hz)
            body_grid = np.unique(np.r_[np.arange(0, n, max(1, ctx.samples(.001))), n-1])
            log_pitch = np.log2(freq[body_grid])
            if self.body_curve_fade or upper:
                # Follow the sounding note through a slur at the score's tuning.
                pitch_grid = v.pitch+12.*(log_pitch-np.log2(v.freq))
            if self.body_curve_fade:
                blend = np.interp(pitch_grid, self.body_curve_fade, (0., 1.))
                body_mix = blend*blend*(3.-2.*blend)
            if upper:
                # The stopped-note table loses its last measured row above A4.
                # Follow the resonance in Hz as different orders pass through
                # it. Taper past the upper Iowa A/D string measurements.
                blend = np.interp(pitch_grid, (68., 73., 81., 86.), (0., 1., 1., 0.))
                upper_mix = upper*blend*blend*(3.-2.*blend)
                upper_axis = np.log2((300., 500., 1100., 1300., 1600., 2100., 2500., 3200., 4200.))
            if presence:
                # The same harmonic crosses the bridge band at different
                # stops. Follow the bowed pitch continuously through slurs.
                register = np.interp(freq[body_grid], (110., 150., 200., 310., 380.), (7., 7., 4., 4., 0.))
                bridge_axis = np.log2((950., 1600., 2400., 3150., 4200., 5000.))
        amount = bow_sensitivity('bow_fluctuation', v.params.get('bow_fluctuation', self.bow_fluctuation))
        if amount and n:
            clock, levels = bow_fluctuations(t, min(count, 24), amount, rng)
        if (self.bow_variation or self.bow_variation_layers) and n and count:
            # Use written pitch, not the vibrato excursion, for the amount
            # of random motion. Leave deterministic resonances intact.
            def scales(axis):
                keys = v.pitch+np.interp(axis, t, offsets) if moving else np.full(len(axis), v.pitch)
                if self.bow_variation_layers:
                    speed = np.interp(axis, t, touch) if moving else np.full(len(axis), touch)
                    return layered_variation(self.bow_variation_layers, keys, speed, count)
                return variation_scale(self.bow_variation, keys, count)

            if stroke is not None:
                weights = scales(stroke.time)
                stroke.gain[:, :weights.shape[1]] **= weights
            if amount:
                for k, scale in enumerate(scales(clock).T):
                    levels[k] **= scale
        rotation = 0.
        build = 0.
        crossings = ()
        contacts = ()
        pressure = 0.
        if isinstance(self, Violin):
            pressure = violin_bridge.crossing_pressure(v.params.get('crossing_pressure', self.crossing_pressure))
            if pressure and not self.crossing_time:
                raise ValueError('crossing_pressure requires crossing_time')
        if bridge is not None and moving and self.crossing_time:
            crossings = violin_bridge.crossings(v, self.violin_string, t, self.crossing_time)
        if bridge is not None and moving and self.contact_time:
            contacts = violin_bridge.crossings(v, self.violin_string, t, self.contact_time, contact=True)
        if isinstance(self, Cello):
            rotation = .25 * bow_sensitivity('bow_asymmetry', v.params.get('bow_asymmetry', self.bow_asymmetry))
            build = bow_sensitivity('bow_build', v.params.get('bow_build', self.bow_build))
            if build and not self.bow_onset:
                raise ValueError('bow_build requires bow_onset')
        for k in range(1, count + 1):
            hz = (freq if moving or bridge is not None else v.freq) * k
            body = 0.35 + sum(g / (1 + ((hz - f / self.body_size) / (w / self.body_size)) ** 2)
                              for f, w, g in ((460, 100, 0.9), (550, 90, 0.7), (2400, 700, 1.8)))
            amp = body * np.exp(-(k - 1) / (8 + 30 * controls['pressure'] * touch)) / k
            if bridge is not None:
                amp *= np.interp(t, bridge.t, bridge.gain[:, k-1])
            elif moving:
                amp *= np.clip((.47*ctx.sr-hz)/(.04*ctx.sr), 0., 1.)
            if stroke is not None:
                amp *= np.interp(t, stroke.time, stroke.gain[:, k-1])
            if coloured and k <= colour_count:
                change = vibrato_colour(centre, finger, k, colour)
                amp *= np.interp(t, t[knots], change)
            if amount and n and k <= len(levels):
                amp *= np.interp(t, clock, levels[k-1])
            # A common angular offset changes relative harmonic phase without
            # shifting the bow clock. Keep the turn component in quadrature.
            angle = 2 * np.pi * k * phase
            if phase_motion is not None and 2 <= k <= 5:
                angle += np.interp(t, phase_axis, phase_motion[k-2])
            if rotation:
                angle += rotation
            partial = amp * np.sin(angle)
            if crossings:
                violin_bridge.cross_partial(partial, amp, angle, hz, ctx.sr, crossings, pressure, k)
            if contacts:
                violin_bridge.contact_partial(partial, amp, angle, hz, ctx.sr, contacts, k, self.finger_ring)
            if onset:
                # The bright slip precedes the stable low-frequency motion.
                partial *= 1. + bite * np.interp(hz, (480., 1250., 2700.), (0., .24, 1.46))
            if turns:
                partial *= drive
                partial[changes] += amp[changes]*ring[changes]*np.cos(angle[changes])
            if (rows or tables) and n and k <= gains.shape[1]:
                response = np.interp(t, t[grid], gains[:, k-1])
                partial *= response
                if shape or chamber:
                    amp = amp*response
            if partial_points is not None and k < partial_points.shape[1]:
                multiplier = np.interp(t, partial_points[:, 0], partial_points[:, k])
                partial *= multiplier
                if shape or chamber:
                    amp = amp*multiplier
            if chamber:
                string_power += np.square(amp)
            if shape:
                # Normalize the actual partial amplitudes, including body and
                # manual gains, without tracking peaks or individual phases.
                factor = 1.
                if use_tilt:
                    slope = tilt_curve*np.log2(k) if tilt_curve is not None else db*(tilt*np.log2(k))
                    factor = 10.**(np.clip(slope, -18., 18.)/20.)
                if string_gain is not None:
                    factor = factor * string_gain(k)
                if k <= len(self.bow_balance):
                    factor = factor * 10.**(self.bow_balance[k-1]/20.)
                if use_body and n:
                    log_mode = log_pitch + np.log2(k)
                    correction = np.interp(log_mode, body_axis, body_db) if self.body_curve else 0.
                    if self.body_curve_fade:
                        correction *= body_mix
                    if presence:
                        band = np.interp(log_mode, bridge_axis, (0., .14, .8, 1., .85, 0.))
                        correction = correction + presence*register*band
                    if upper:
                        high_db = np.interp(log_mode, upper_axis, (0., -3., -4., -2., 4., 8., 6., 2., 0.))
                        correction = correction + upper_mix*high_db
                    if correction.any():
                        factor = factor * np.interp(t, t[body_grid], 10.**(correction/20.))
                original_power += np.square(amp)
                tilted_power += np.square(amp*factor)
                partial *= factor
            if lifting:
                tail.damp(partial, k*final)
            if violin_lift and k > 1:
                partial[lift_start:] *= upper_tail
            y += partial
        if shape:
            y *= np.sqrt(np.divide(original_power, tilted_power, out=np.ones(n), where=tilted_power > 0))
        # Consume the legacy draw even with a separate noise seed: the later
        # amplitude phase and the caller's next voice must keep their old stream.
        if moving:
            # A longer last note must not change earlier amplitude modulation.
            modulation_phase = rng.uniform(0, 2 * np.pi)
        excitation = rng.normal(size=n)
        if noise_seed is not None:
            excitation = np.random.default_rng(noise_seed).normal(size=n)
        highpass = corners['bow_noise_highpass']
        entry = low_gain = None
        if bridge is not None:
            if self.entry_profile and v.pitch > 69 and not v.params.get('legato'):
                entry, low_gain = violin_bridge.entry_gains(self.entry_profile, t, v.dur, attack, v.pitch, v.vel)
            if violin_lift:
                if low_gain is None:
                    low_gain = np.ones(n)
                low_gain[lift_start:] *= low_tail
            y = violin_bridge.disperse(y,ctx.sr)
            noise = violin_bridge.friction(excitation, t, bridge, ctx.sr, air=self.air_mode,
                                           freq=freq, touch=touch, low_gain=low_gain)/.025
            if crossings and pressure:
                violin_bridge.crossing_friction(noise, crossings, pressure)
            if highpass is not None:
                noise = filt(noise, "highpass", highpass, ctx.sr, 0.7)
        elif chamber:
            y = bow_texture.disperse(y,ctx.sr)
            noise = bow_texture.friction(excitation,freq,string_power,ctx.sr)
            if highpass is not None:
                noise = filt(noise, "highpass", highpass, ctx.sr, 0.7)
        else:
            if highpass is None:
                highpass = min(1000 / self.body_size, ctx.sr * 0.3)
            noise = filt(excitation, "highpass", highpass, ctx.sr, 0.7)
        if corners['bow_noise_lowpass'] is not None:
            noise = filt(noise, 'lowpass', corners['bow_noise_lowpass'], ctx.sr, 0.7)
        if db is not None and friction:
            noise *= 10.**(np.clip(-friction*db, -12., 12.)/20.)
        if turns:
            noise *= rub
        if stroke is not None:
            noise *= np.interp(t, stroke.time, stroke.rosin)
        if onset:
            noise *= 1. + 1.85 * bite
        if lifting:
            noise[tail.start:] *= tail.friction
        y += controls['bow_noise'] * noise
        if self.bow_edge or self.bow_air or 'bow_edge' in v.params or 'bow_air' in v.params:
            from notes.engine.bow_phrase import bow_treble

            edge = bow_dynamics_points(v.params.get('bow_edge', self.bow_edge))
            air = bow_dynamics_points(v.params.get('bow_air', self.bow_air))
            y = bow_treble(y, ctx.sr, bow_levels(edge, t, v.dur), bow_levels(air, t, v.dur))
        if not moving:
            modulation_phase = rng.uniform(0, 2 * np.pi)
        if stroke is None:
            y *= 1 + 0.025 * np.sin(2 * np.pi * 1.4 * t + modulation_phase)
        else:
            y *= 1 + (1.-texture)*0.025*np.sin(2*np.pi*1.4*t+modulation_phase)
            y *= np.interp(t, stroke.time, stroke.level)
        if swell:
            y *= 10.**(swell_db/20.)
        if bridge is None:
            env = adsr(ctx.samples(v.dur), n, ctx.sr, attack, 0.3, 0.88, release)
            if onset:
                # Fast capture followed by a slower transfer of bow energy.
                rise = .37 * -np.expm1(-u / .019) + .63 * -np.expm1(-u / .32)
                gate = adsr(ctx.samples(v.dur), n, ctx.sr, .001, .3, 1., release)
                env += onset * (.88 * rise * gate - env)
                if build:
                    # Longer strokes can build pressure gradually. For short
                    # notes use the same compressed, frozen clock as the bite.
                    depth = np.interp(v.vel, (.35, .65, .90), (13., 11., 5.))
                    time = u/.23
                    loss = depth*np.exp(-time)*(1.-np.minimum(time/4., 1.)**6)
                    env *= 10.**(-build*loss/20.)
            if lifting:
                env[end:] = env[end]
        else:
            softness = bow_sensitivity('soft_entry', v.params.get('soft_entry', self.soft_entry))
            rise = bow_sensitivity('pressure_rise', v.params.get('pressure_rise', self.pressure_rise))
            env = violin_bridge.envelope(t, ctx.samples(v.dur)/ctx.sr, attack, self.release,
                                         v.vel, touch[-1] if moving else v.vel,
                                         soft_entry=0. if v.params.get('legato') else softness,
                                         pressure_rise=0. if v.params.get('legato') else rise, lift=violin_lift)
            if entry is not None:
                env *= entry
        if n:
            count = min(n, max(2, ctx.samples(0.002)))
            env[-count:] *= np.linspace(1, 0, count)
        gain = touch**1.5 if moving else vel_gain(v.vel)
        if isinstance(self, Cello) and self.register_balance:
            # Follow the player's fingering, not vibrato or bow jitter.
            # The two low body peaks overlap near A3 on the standard body.
            center = 57.4 + 12. * np.log2(2.2 / self.body_size)
            pitch = v.pitch + offsets if moving else v.pitch
            peak = np.exp(-.5 * ((pitch - center) / 3.2)**2)
            gain = gain * 10.**(-4.5 * self.register_balance * peak / 20.)
        if bridge is not None:
            gain = gain*np.interp(t, bridge.t, bridge.amplitude)
        if db is not None:
            gain = gain*10.**(db/20.)
        if moving and '_bow_dips' in v.params:
            soften_changes(y, ctx.sr, v.params['_bow_dips'])
        wave = _body_equalize(self.level * gain * y * env, ctx.sr, body_eq, release)
        if self.body_phase:
            wave = bow_texture.rotate(wave, ctx.sr, self.body_phase)
            fade = min(len(wave), ctx.samples(.002))
            if fade:
                wave[-fade:] *= np.linspace(1., 0., fade)
        return damp_turns(wave, ctx.sr, drive, damping) if turns and damping and n else wave

    @staticmethod
    def _colour_points(rows):
        try:
            points = bow_dynamics_points(rows)
        except ValueError as exc:
            raise ValueError("bow_colour needs increasing positions in [0,1] and numeric slopes") from exc
        if any(abs(slope) > 4. for _, slope in points):
            raise ValueError("bow_colour needs slopes in [-4,4] dB per octave")
        return points


@register_instrument("violin")
@dataclass(frozen=True, kw_only=True)
class Violin(BowedString):
    """Solo violin body and bow preset."""

    violin_model: str = "classic"
    violin_string: str = "auto"
    string_responses: tuple = ()
    violin_color: float = 0.
    bow_grain: float = 1.
    bow_capture: float = 0.
    soft_entry: float = 0.
    pressure_rise: float = 0.
    air_mode: tuple = ()
    entry_profile: tuple = ()
    bow_release: float = 0.
    partial_phase: float = 0.
    rosin_balance: float = 0.
    attack_times: tuple[tuple[float, float], ...] = ()
    crossing_time: float = 0.
    crossing_pressure: float = 0.
    contact_time: float = 0.
    finger_ring: float = 0.

    def __post_init__(self):
        super().__post_init__()
        if self.violin_model not in ('classic', 'concert'):
            raise ValueError('violin_model needs classic or concert')
        violin_bridge.check_string(self.violin_string)
        if (type(self.contact_time) not in (int, float) or not 0 <= self.contact_time <= .4
                or (self.contact_time and self.violin_model != 'concert')):
            raise ValueError('contact_time needs a concert violin and 0..0.4 seconds')
        bow_sensitivity('finger_ring', self.finger_ring)
        if self.finger_ring and not self.contact_time:
            raise ValueError('finger_ring requires contact_time')
        if (type(self.crossing_time) not in (int, float) or not 0 <= self.crossing_time <= .4
                or (self.crossing_time and self.violin_model != 'concert')):
            raise ValueError('crossing_time needs a concert violin and 0..0.4 seconds')
        object.__setattr__(self, 'crossing_pressure', violin_bridge.crossing_pressure(self.crossing_pressure))
        if self.crossing_pressure and not self.crossing_time:
            raise ValueError('crossing_pressure requires crossing_time')
        object.__setattr__(self, 'attack_times', violin_bridge.attack_times(self.attack_times))
        if self.attack_times and self.violin_model != 'concert':
            raise ValueError('attack_times requires the concert model')
        bow_sensitivity('rosin_balance', self.rosin_balance)
        if self.rosin_balance and self.violin_model != 'concert':
            raise ValueError('rosin_balance requires the concert model')
        bow_sensitivity('partial_phase', self.partial_phase)
        if self.partial_phase and self.violin_model != 'concert':
            raise ValueError('partial_phase requires the concert model')
        object.__setattr__(self, 'air_mode', violin_bridge.air_mode(self.air_mode))
        if self.air_mode and self.violin_model != 'concert':
            raise ValueError('air_mode requires the concert model')
        object.__setattr__(self, 'entry_profile', violin_bridge.entry_profile(self.entry_profile))
        if self.entry_profile and self.violin_model != 'concert':
            raise ValueError('entry_profile requires the concert model')
        bow_sensitivity('bow_release', self.bow_release)
        if self.bow_release and self.violin_model != 'concert':
            raise ValueError('bow_release requires the concert model')
        tables = string_responses(self.string_responses, violin_bridge.NAMES, violin_bridge._index)
        if tables and self.violin_model != 'concert':
            raise ValueError('string_responses requires the concert model')
        object.__setattr__(self, 'string_responses', tables)
        bow_sensitivity('violin_color', self.violin_color)
        if self.violin_model != 'concert' and self.violin_color:
            raise ValueError('violin_color requires the concert model')
        bow_sensitivity('bow_grain', self.bow_grain)
        bow_sensitivity('bow_capture', self.bow_capture)
        if self.violin_model != 'concert' and self.bow_capture:
            raise ValueError('bow_capture requires the concert model')
        bow_sensitivity('soft_entry', self.soft_entry)
        bow_sensitivity('pressure_rise', self.pressure_rise)
        if self.violin_model != 'concert' and self.pressure_rise:
            raise ValueError('pressure_rise requires the concert model')
        if self.violin_model != 'concert' and self.soft_entry:
            raise ValueError('soft_entry requires the concert model')
        if self.violin_model != 'concert' and self.violin_string != 'auto':
            raise ValueError('violin_string requires the concert model')

    def to_spec(self):
        spec = super().to_spec()
        if not self.bow_capture:
            spec.pop('bow_capture')
        if not self.partial_phase:
            spec.pop('partial_phase')
        if not self.rosin_balance:
            spec.pop('rosin_balance')
        if not self.attack_times:
            spec.pop('attack_times')
        if not self.crossing_time:
            spec.pop('crossing_time')
        if not self.contact_time:
            spec.pop('contact_time')
        if not self.finger_ring:
            spec.pop('finger_ring')
        if not self.crossing_pressure:
            spec.pop('crossing_pressure')
        if not self.soft_entry:
            spec.pop('soft_entry')
        if not self.pressure_rise:
            spec.pop('pressure_rise')
        if not self.air_mode:
            spec.pop('air_mode')
        if not self.entry_profile:
            spec.pop('entry_profile')
        if not self.bow_release:
            spec.pop('bow_release')
        if not self.string_responses:
            spec.pop('string_responses')
        return spec

    @classmethod
    def concert(cls, **overrides):
        """Enable string-aware radiation, friction and pitch microvariation.

        Choose violin_string per note, including within a slur. Auto selects
        the highest available string. With violin_string="phrase", plan
        the whole slur to limit hand shifts and unnecessary crossings.
        Notes outside a slur retain automatic selection. Explicit string
        names on individual notes take precedence. bow_capture (0..1) adds a short
        velocity-dependent friction transient once per bow phrase.
        air_mode (frequency, Q per section, soft dB, loud dB) adds a low
        resonance on high stops. Levels refer to bow_noise=.016 at
        velocities .35 and .9, respectively. Empty keeps the broad band.
        contact_time (0..0.4 seconds) damps and restarts same-string notes
        at intervals of two semitones or more on quick shifts (<=100 ms).
        finger_ring (0..1) adds residual low modes when lifting a finger
        onto an open string or releasing a high octave. Requires contact_time.
        crossing_time (0..0.4 seconds) overlaps two sounding strings for
        quick string changes within a slur. Zero keeps the pitch glide.
        crossing_pressure (-1..1, also per slur) ranges from a light
        sweep to a firmly supported crossing. Zero preserves the blend.
        attack_times pairs initial velocity with attack time in seconds.
        The curve replaces attack for fresh strokes and clamps at each end.
        rosin_balance (0..1, also per note) softens high harmonics while
        bringing out the broadband bow contact on upper strings.
        partial_phase (0..1) varies the phase of harmonics 2–5 relative
        to the fundamental, without resetting at finger changes.
        bow_release (0..1) lets the fundamental outlast the overtones
        at the end of a high stroke, using the final written velocity.
        soft_entry (0..1) eases in the whole stroke by up to 5 dB below
        mf (velocity .65). A note can override it with .param(soft_entry=...).
        pressure_rise (0..1, also per note) blends from the existing entry
        to a slower dynamic-dependent onset, once per non-legato stroke.
        Explicit G, D, A accept 0..17 semitones
        above open, E accepts 0..29. bow_grain (0..1) scales the slow drift
        and harmonic flutter independently of bow_noise and vibrato.
        violin_color blends two radiation profiles in dB. 0 is the DPA
        response and 1 is the brighter, more even Neumann variant.
        """
        return cls(violin_model="concert", **{"release": .50, "level": .21, **overrides})

    @classmethod
    def chamber(cls, **overrides):
        """Restrained finger vibrato and a gradual pressure rise for sustained lines."""
        settings = dict(
            pressure=.47, bow_noise=.016, release=.39, bow_capture=1., soft_entry=1.,
            pressure_rise=.25, bow_texture=.83, bow_swell=.45, bow_fluctuation=.60,
            vibrato=.058, vibrato_wander=.85, vibrato_colour=.75,
            vibrato_profile=((0., .1, .9), (.32, .97, 1.), (.74, 1.1, 1.03), (1., .51, .94)),
        )
        return cls.concert(**{**settings, **overrides})


@register_instrument("cello")
@dataclass(frozen=True, kw_only=True)
class Cello(BowedString):
    """Larger body, slower bow attack and slower vibrato.

    bow_release (0..1) models a bow lifting from a stopped string.
    Use release=.82 for the full natural decay. Shorter releases compress it.
    Apply .param(bow_end="stop" | "lift" | "ring") to a note or complete
    slur to select a short stop, normal lift or early lift with a ringing bass.
    register_balance (0..1) eases the overlap of the two body resonances
    near A3 by up to 4.5 dB, tracking pitch through a connected phrase.
    Use a lower setting to keep more of the instrument's natural emphasis.
    cello_string selects C, G, D or A for a note or an entire instrument.
    string_responses maps these names to bow_response tables, selected
    by written fingering or auto. Calibrated strings replace generic
    fingering colour. A per-note bow_response overrides the tables.
    Auto selects the highest playable open string. The default 'neutral'
    retains the original response. Within a slur each note can choose a
    string using .param(cello_string="D"). Only timbre changes.
    position_colour (0..1) adds a register and stopping-length response
    for selected strings, including auto. Neutral notes are unaffected.
    relative_strings=True preserves the existing instrument response on
    the automatic fingering. An explicit lower string applies only its
    gain ratio to that reference at the same written pitch and velocity.
    """

    program: int | None = 42
    body_size: float = 2.2
    bow_tilt: float = .17
    bow_noise_response: float = .5
    attack: float = 0.16
    vibrato_rate: float = 4.7
    cello_model: str = "classic"
    bow_onset: float = 0.
    bow_release: float = 0.
    register_balance: float = 0.
    cello_string: str = "neutral"
    string_responses: tuple = ()
    position_colour: float = 0.
    relative_strings: bool = False
    bow_detail: float = 0.
    bow_asymmetry: float = 0.
    bow_build: float = 0.
    bridge_presence: float = 0.
    upper_resonance: float = 0.

    def release_time_for(self, params):
        from notes.engine.cello_release import ending

        return ending(params, self.release)

    def __post_init__(self):
        super().__post_init__()
        if self.cello_model not in ('classic', 'chamber'):
            raise ValueError('cello_model needs classic or chamber')
        bow_sensitivity('bow_onset', self.bow_onset)
        bow_sensitivity('bow_release', self.bow_release)
        bow_sensitivity('register_balance', self.register_balance)
        bow_sensitivity('bow_detail', self.bow_detail)
        bow_sensitivity('bow_asymmetry', self.bow_asymmetry)
        bow_sensitivity('bow_build', self.bow_build)
        bow_sensitivity('bridge_presence', self.bridge_presence)
        bow_sensitivity('upper_resonance', self.upper_resonance)
        if self.bow_build and not self.bow_onset:
            raise ValueError('bow_build requires bow_onset')
        cello_contact.check_string(self.cello_string)
        object.__setattr__(self, 'string_responses', cello_contact.string_responses(self.string_responses))
        bow_sensitivity('position_colour', self.position_colour)
        if type(self.relative_strings) is not bool:
            raise ValueError('relative_strings must be boolean')

    def to_spec(self):
        spec = super().to_spec()
        if self.cello_model == 'classic':
            spec.pop('cello_model')
        if not self.bow_onset:
            spec.pop('bow_onset')
        if not self.bow_release:
            spec.pop('bow_release')
        if not self.register_balance:
            spec.pop('register_balance')
        if not self.bow_detail:
            spec.pop('bow_detail')
        if not self.bow_asymmetry:
            spec.pop('bow_asymmetry')
        if not self.bow_build:
            spec.pop('bow_build')
        if not self.bridge_presence:
            spec.pop('bridge_presence')
        if not self.upper_resonance:
            spec.pop('upper_resonance')
        if self.cello_string == 'neutral':
            spec.pop('cello_string')
        if not self.string_responses:
            spec.pop('string_responses')
        if not self.position_colour:
            spec.pop('position_colour')
        if not self.relative_strings:
            spec.pop('relative_strings')
        return spec

    @classmethod
    def sostenuto(cls, **overrides):
        """Stopped cello for sustained strokes with minimal periodic vibrato."""
        settings = dict(
            cello_string="auto", relative_strings=True, position_colour=1., register_balance=.66,
            bow_asymmetry=1., bow_build=.8, bow_swell=.7, vibrato=.035, vibrato_rate=4.83,
            vibrato_wander=.8, vibrato_colour=.65, shift_vibrato=.9, open_vibrato=.05,
            vibrato_profile=((0., .05, .86), (.36, .8, .97), (.72, 1.1, 1.), (1., .53, .92)),
            quiet_finger=1., finger_smoothing=1.,
        )
        return cls.arco(**{**settings, **overrides})

    @classmethod
    def arco(cls, **overrides):
        """Stopped cello with a single evolving contact through each slur.

        bow_detail (0..1) redistributes bow_texture motion by harmonic
        order. It has no effect with bow_texture=0. Vibrato is independent
        and defaults to off. Use bow_end on notes to choose their release.
        bow_asymmetry (0..1, also per note) rotates each harmonic up to
        0.25 radians to shape peaks without changing modal frequencies.
        bow_build (0..1, also per note) eases in pressure once per bow,
        with a shorter rise on stronger and shorter notes.
        bridge_presence (0..1) redistributes harmonic power towards 2.4–4.2 kHz,
        tapering the adjustment in the upper register. Friction stays separate.
        upper_resonance (0..1) restores the 1.6–3.2 kHz body response in
        high positions. It fades in over MIDI 68–73 and out over 81–86.
        """
        options = dict(bow_texture=1., bow_detail=1., bow_onset=1.,
                       pressure=.49, bow_noise=.016, bow_noise_lowpass=4200.)
        return cls.stopped(**{**options, **overrides})

    @classmethod
    def chamber(cls, **overrides):
        """Stopped cello with independent partial motion and coloured friction.

        bow_texture=0 retains just the phase response and pressure-linked
        contact. As with stopped(), pass vibrato explicitly when desired.
        """
        return cls.stopped(**{'cello_model': 'chamber', 'bow_texture': 1., **overrides})

    @classmethod
    def stopped(cls, **overrides):
        """Shared body and harmonic-order shaping for stopped pitches.

        Calibrated at mf, with vibrato off. The steady-level correction
        is interpolated over C2 through A4, fading to zero over the next
        four semitones. Pass vibrato explicitly for an expressive part.
        """
        from notes.engine.cello_contact import stopped_table

        settings = dict(vibrato=0., bow_response=stopped_table())
        return cls(**{**settings, **overrides})

    @classmethod
    def open_strings(cls, *, bow_position=0., bow_speed=0., **overrides):
        """Calibrated open-string tone, with vibrato off by default.

        bow_position runs from -1 (over the fingerboard) to +1 (near
        the bridge). bow_speed runs from -1 (slow) to +1 (fast). The
        three dynamics anchors are velocities .50, .65 and .80.
        These are relative controls. Other pitches interpolate the four
        open strings using bow_response, not a model of stopping position.
        The IR stores ordinary cello controls and needs no external files.
        """
        from notes.engine.cello_contact import response_table

        settings = dict(vibrato=0., bow_noise=.006, bow_noise_lowpass=3200.,
                        bow_response=response_table(bow_position, bow_speed))
        if overrides.get('cello_model') == 'chamber':
            settings.update(bow_noise=.025, bow_noise_lowpass=None)
        return cls(**{**settings, **overrides})
