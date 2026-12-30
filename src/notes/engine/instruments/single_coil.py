"""Procedural single-coil electric guitar with a two-stage decay per mode."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from notes.engine import dual_pickup, electric_launch, round_pick
from notes.engine.articulation import _partial_gain_points, _string_group, pitch_curve
from notes.engine.base import Effect, Instrument, RenderContext, Voice
from notes.engine.coil import OPEN, PICKUPS, STIFFNESS, mode_parameters
from notes.engine.coil_palm import palm_voice
from notes.engine.coil_response import CoilResponse
from notes.engine.dsp import filt, vel_gain
from notes.engine.effects.pedal import PedalDrive
from notes.engine.effects.tone import Filter
from notes.engine.effects.two_stage import TwoStageDrive
from notes.engine.flatwound import flatwound_load
from notes.engine.instruments.strings import ElectricGuitar, _gate, _pick_click, fret_scale
from notes.engine.nickel import neck_voice
from notes.engine.open_strings import validate_sympathetic
from notes.engine.pickup_layout import PickupLayout
from notes.engine.registry import register_instrument
from notes.engine.steel_link import LinkedPluck

# Robust fit to 54 isolated, dry EGFxSet strokes. No sampled data or
# measured phases. See tools/coil_fit.py for units and calibration.
_PARAMS = np.array([
    .064663, .150493, .243435, .002976, .158040, .000632, .963257, .034463, .154482,
    .758061, .496319, .733039, .487321, .952559, 1.015474, -.224198, 6.007442,
    11.443935, 7.54136, 6.453577, 3.154343, 3.389559, 4.156479,
    .394206, .947619, 1.612566, 2.233155, 2.190866, 1.759789, .837199, 2.,
    1.525975, 1.710799, 1.764162, .069322
])
_PARAMS.flags.writeable = False


def _control(key, value, low, high):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.floating, np.integer))
            or not low <= value <= high):
        raise ValueError(f'{key} must be finite in [{low}, {high}]')
    return float(value)


def _wire_contact(index, frequency, signs, hardness):
    """Short high-order motion excited by a pick catching the winding.

    The steel modes carry this energy, so pitch bends move the ridges.
    The contact itself cannot sustain them. Use a much faster loss than
    the one governing the low, freely vibrating string.
    """
    strength = (0., 0., 0., .08, .235, .195)[index]
    profile = np.exp(-.5*((frequency-3350.)/740.)**2)
    norm = max(1., np.linalg.norm(profile))
    return np.copysign(strength*(.22+1.12*hardness)*profile/norm, signs)


def _late_loss(t, index, scale):
    """Additional dB lost by a held string after the first 800 ms.

    Fit to a residual of the whole note after estimating partial *ratios*.
    Bound the extrapolation and ramp the loss rate in over 200 ms. The
    strongest negative correction still leaves every modal decay positive.
    """
    fret = min(14., -12.*np.log2(scale))
    rate = .5*(-1.+2.54*(index >= 3)+.773*(fret-5.))
    u = np.maximum(0., t-.8)
    ramp = np.minimum(.2, u)
    return rate*(u-ramp+2.5*ramp*ramp)


@register_instrument('single_coil_guitar')
@dataclass(frozen=True, kw_only=True)
class SingleCoilGuitar(Instrument):
    """Fretted magnetic guitar with explicit pickup, pluck and decay geometry.

    Specify string=1..6 (high to low) on notes to identify the fret.
    Otherwise select the highest open string that can sound the pitch.
    pick_position and pickup_position are fractions of open length from
    the bridge. The default bridge coil is slanted. Positions are effective
    acoustic parameters. pick_hardness controls relative upper-mode strength.
    sustain scales the slow lifetimes, attack_colour scales the transient.
    contact scales the brief high-mode scrape on the three wound strings.
    fret_damping=1 applies the estimated correction to the late decay rate
    based on fret number and plain versus wound construction.
    response optionally varies each mode's two lifetimes independently
    and adjusts release colour with velocity on ringing notes.
    The steel waveguide handles palm mutes by default. palm_model='contact'
    enables per-string, fret and harmonic losses on muted notes. The
    dimensionless palm_pressure (.2 to 4, also per note) scales loss rates.
    Explicit mute_decay replaces the predicted fundamental T60 before this
    scaling. mute_loss_tilt raises upper losses and mute_rise softens attack.
    The summed pickup path
    uses the same amplifier or PedalDrive and cabinet as ElectricGuitar.
    flatwound() sets up a bridge voice with a separate response for
    each string before clipping and a close-miked combo. Its DI level
    follows the calibration recordings and is lower than the base voice.
    flatwound_bloom (0..1) restores upper partials during the first
    half second of a picked flatwound chord, leaving the click alone.
    Override it on a note or an entire strum via .param(flatwound_bloom=...).
    round_pick() models a broad middle pickup, a finite pluck aperture
    and register-dependent decay. It uses its own string stiffness for
    ringing notes. Muted notes can use the separate contact model.
    wide_pick() has two sensing regions. For these two profiles,
    harmonic_motion controls relative phase and stiffness correction.
    mode_beating (0..1) widens slow polarization beats on the first eight
    modes. A linked left-hand change retains the split of the picked note.
    wire_response (0..1) adjusts the flex pick's treble loss and the
    initial tension rise for each string and speaking length.
    nickel_neck() has separate excitation and loss curves for ringing
    and hand-stopped strings at the neck. For a muted note palm_close
    gives the time in seconds until the palm closes on the string.
    mute_decay then refers to the fundamental before closure. The two
    techniques have different nominal levels, as in the two P2 takes.
    treble_sustain blends the slower late loss of the upper partials
    on the three plain strings. It applies to free nickel notes only.
    palm_timing='gate' follows each muted nickel note's duration in
    seconds, including tempo changes. 'fret' keeps the original response.
    An explicit palm_close in seconds takes priority over both modes.
    For a muted nickel note with explicit string, palm_span in seconds
    sets an independent physical gate and selects gate timing. The MIDI
    note length stays intact. A new pick or a hand stop still takes priority.
    pick_return (0..1) models the hand approaching the next picked note in
    a monophonic part. Both strokes need explicit string numbers.
    In a track, sympathetic (0..3) enables resonance in unused strings.
    For round and wide pickups, sympathetic_model="extended" includes
    higher modes of idle strings and a separate transfer for each pair.
    linked_stops=True carries the string phases into an explicit legato
    change on the same numbered string for round and wide pickups.
    A note's damp_strings=(6, 5) for example stops the low E and A.
    """
    pickup: str = 'bridge'
    pickup_position: float | None = None
    pick_position: float | None = None
    pick_hardness: float = .7
    attack_colour: float = 1.
    contact: float = 1.
    fret_damping: float = 0.
    flatwound_bloom: float = 0.
    upper_balance: float = 0.
    sustain: float = 1.
    response: CoilResponse | Mapping[str, float] | None = None
    polarization: float = .19
    pitch_attack: float = 5.
    wire_response: float = 0.
    linked_stops: bool = False
    pick_noise: float = .38
    release: float = .06
    level: float = .30
    amplified: bool = True
    drive_stage: PedalDrive | TwoStageDrive | Mapping[str, Any] | None = None
    drive: float = .65
    tone: float = .5
    cabinet: str = 'greenback'
    damp_replucks: bool = True
    voicing: str = 'standard'
    palm_model: str = 'waveguide'
    palm_pressure: float = 1.
    treble_sustain: float = 0.
    palm_timing: str = 'fret'
    sympathetic: float = 0.
    sympathetic_model: str = 'standard'
    pick_return: float = 0.
    harmonic_motion: float = 0.
    pick_model: str = 'fixed'
    pick_lead: float = 0.
    layout: PickupLayout | Mapping[str, float] | None = None
    pick_softness: float = 0.
    pick_focus: float = 0.
    length_loss: float = 0.
    wire_dispersion: float = 0.
    wound_loss: float = 0.
    b_string_loss: float = 0.  # Frequency-dependent losses on the B string.
    fret_response: float | tuple[float, float] = 0.
    neck_only: bool = False
    neck_profile: str = "standard"
    bridge_only: bool = False
    pick_envelopes: tuple = ()
    bridge_attack: float = 0.
    bridge_profile: str = "standard"
    fret_excitation: float = 0.
    pull_off_level: float = 0.
    pick_treble: tuple = ()
    fret_losses: tuple[tuple[float, ...], ...] = ()
    pickup_balance: tuple[tuple[float, ...], ...] = ()
    wide_colour: float | tuple[float, ...] = 0.
    mode_beating: float = 0.
    wide_decay: float = 0.
    match_fret_level: bool = False
    fret_contact: float = 0.
    rhythm_body: float = 0.
    plain_response: float = 0.
    fret_colour: float = 0.
    trill_response: float = 0.
    partial_beats: float = 0.
    pick_decay: float = 0.
    pick_rounding: float = 0.

    @classmethod
    def flex_pick(cls, *, wide=False, **overrides):
        """Moving pick, string-dependent modal motion and up to 40 ms of preparation.

        Use pick_lead=0 to suppress the prefix. On an individual note set
        pick_lead to a shorter time, or contact=0 to omit the pick noise.
        """
        factory = cls.wide_pick if wide else cls.round_pick
        options = dict(pick_model='flex', pick_lead=electric_launch.MAX_LEAD,
                       polarization=.12 if wide else .08)
        return factory(**{**options, **overrides})

    @classmethod
    def dual_pick(cls, **overrides):
        """Two magnetic pickups with a moving pluck and finite sensing widths.

        Both pickups are active by default. neck_only=True selects a single
        neck sensing site for the free string. pickup_position then sets its
        position directly. Muted voices and the electrical load are unchanged.
        For neck_only=True, neck_profile selects "standard", "single" or
        "humbucker". These are instrument and pick voicings, not coil wiring.
        bridge_only=True selects a single bridge humbucker on the same
        free-string path. It cannot be combined with neck_only.
        bridge_profile="warm" models the darker sustained upper partials
        of the EG-IPT bridge on strings 1 and 2. The default is "standard".
        bridge_attack (0..1) fills the high E pick envelope for this
        pickup, softening its initial upper harmonics. Leave the first
        table empty if supplying separate envelopes for the other strings.

        For a direct signal use amplified=False. The integrated layout
        supersedes the optional layout and wire_response of flex_pick.
        pickup_balance gives ten relative modal gains in dB per string,
        high E first. Empty rows leave the pickup response unchanged.
        fret_losses rows give string, fret and extra dB/s for H1 to H6
        on a held note. Use the same position map across pickup switches.
        pick_treble accepts six rows of four dB offsets at 50, 140, 295
        and 405 ms for upper modes. Empty rows leave a string unchanged.
        pick_envelopes accepts six tables of (seconds, H1 gain, H2 gain, ...)
        from high E to low E. Supply () for a string that needs no adjustment.
        Applies to picked notes only, before pickup loading and effects.
        Set pick_softness in [0, 1] to soften the initial upper partials
        and retain their shimmer as the picked string decays.
        pick_focus=1 concentrates pick contact in the last few milliseconds
        before release. It leaves the vibrating string and score clock intact.
        length_loss=1 uses length-dependent modal losses on held notes,
        fading in after 300 ms. The global sustain control scales both rates.
        wire_dispersion=1 adjusts stiffness by string. Explicit per-note
        stiffness still takes priority.
        With length_loss enabled, wound_loss=1 refines overtone decay on
        strings 4-6 without changing the fundamental loss rate.
        b_string_loss=1 adjusts partial losses on string 2 from 60 to 920 ms.
        With linked_stops=True, fret_response=1 changes the excitation
        of linked hammer-ons and pull-offs according to the interval.
        A pair (hammer-on, pull-off) controls the two techniques separately.
        For the warm bridge, fret_excitation (0..1) adds finger-driven
        upper modes at a linked stop, independently of the pick attack.
        pull_off_level (0..1) varies the strength of a linked release
        with its destination fret, string and interval.
        pick_rounding (0..1) softens the upper modes of a ringing attack
        before the strings meet in the amp. It fades out within 160 ms.
        pick_decay (0..1) adds up to 8 dB of early energy loss on ringing
        picked strings. Palm mutes and linked continuations keep their envelopes.
        partial_beats (0..1) increases the motion of H3/H4 on plain strings
        with both pickups, preserving fundamental and second-mode beating.
        trill_response (0..1) lets one- or two-fret trills on strings 1–3
        lose energy beyond the normal legato floor from the fourth note.
        Explicit fret_level_db overrides it. A new pick resets the count.
        fret_colour (0..1) separates hammer-on and pull-off excitation
        on linked plain strings with both pickups. After contact the
        six lowest modes use the same extra losses as plain_response.
        plain_response (0..1) models a richer onset and faster partial
        decay on the top three strings with both pickups. The first six
        modes keep their individual losses through the held note.
        upper_balance (0..1) restores H2-H7 on high plain strings with
        both pickups active. It fades in above E4 and preserves the
        modal norm before amplification. Hard picks need less correction.
        For a specific linked hammer-on or pull-off, fret_level_db
        (-24..6 dB) sets the string RMS relative to the preceding note.
        This takes precedence over pull_off_level and relative velocity.
        match_fret_level measures the target over the same 40 ms windows
        as the DI analyzer, skipping the initial finger transient.
        fret_contact (0..1) adds a short wire impact and frequency-dependent
        damping around connected changes. Requires the dual pickup model.
        """
        options = dict(pick_model='dual', pick_lead=electric_launch.MAX_LEAD, polarization=.12)
        return cls.wide_pick(**{**options, **overrides})

    @classmethod
    def round_pick(cls, **overrides):
        """Middle pickup for ringing notes, calibrated at velocity .75.

        For moderate breakup the stock pedal pads the DI by 23 dB. Pass
        drive_stage=PedalDrive.rodent() for the unattenuated test level.
        The amplifier-off path is independent of this setting.
        """
        options = dict(voicing='round', pickup='middle', palm_model='contact', harmonic_motion=1.,
                       drive_stage=PedalDrive.rodent(input_db=-23.), cabinet='combo')
        return cls(**{**options, **overrides})

    @classmethod
    def wide_pick(cls, **overrides):
        """Broader sensing aperture, opposite polarity and independent modal losses.

        For the fixed pluck, wide_colour (0..1) adjusts modal pickup gain
        by string and frequency before clipping, leaving the scrape alone.
        Pass six amounts from high E to low E for independent control.
        wide_decay (0..1) reshapes early losses on strings 1–3 while
        preserving the fundamental and the late decay rate.
        """
        return cls.round_pick(**{'voicing': 'wide', **overrides})

    @classmethod
    def nickel_neck(cls, **overrides):
        """P2 nickel strings, neck pickup, with a timed palm stop on muted notes."""
        options = dict(voicing='nickel', pickup='neck', palm_model='contact', treble_sustain=1.)
        return cls(**{**options, **overrides})

    @classmethod
    def flatwound(cls, **overrides):
        """Effective bridge sound for chord work. Set amplified=False for DI."""
        options = dict(voicing='flatwound', response=CoilResponse.preset('egfx'),
                       fret_damping=1., pickup='bridge', cabinet='combo')
        return cls(**{**options, **overrides})

    def _chain(self) -> ElectricGuitar:
        return ElectricGuitar(pickup=self.pickup, amplified=self.amplified, drive_stage=self.drive_stage,
                              drive=self.drive, tone=self.tone, cabinet=self.cabinet, pickup_q=.7,
                              damp_replucks=self.damp_replucks)

    def __post_init__(self):
        validate_sympathetic(self)
        object.__setattr__(self, 'rhythm_body', _control('rhythm_body', self.rhythm_body, 0., 1.))
        if self.rhythm_body and self.pick_model != 'dual':
            raise ValueError('rhythm_body requires dual pick_model')
        object.__setattr__(self, 'fret_contact', _control('fret_contact', self.fret_contact, 0., 1.))
        if self.fret_contact and not (self.linked_stops and self.pick_model == 'dual'):
            raise ValueError('fret_contact requires dual pick_model and linked_stops')
        if type(self.match_fret_level) is not bool or (self.match_fret_level and not self.linked_stops):
            raise ValueError('match_fret_level requires linked_stops and a boolean')
        object.__setattr__(self, 'mode_beating', _control('mode_beating', self.mode_beating, 0., 1.))
        object.__setattr__(self, 'wide_decay', _control('wide_decay', self.wide_decay, 0., 1.))
        if self.wide_decay and (self.voicing != 'wide' or self.pick_model != 'fixed'):
            raise ValueError('wide_decay requires wide_pick with fixed pick_model')
        colour = self.wide_colour
        if isinstance(colour, (tuple, list)):
            if len(colour) != 6:
                raise ValueError('wide_colour requires six string amounts')
            colour = tuple(_control('wide_colour', value, 0., 1.) for value in colour)
        else:
            colour = _control('wide_colour', colour, 0., 1.)
        object.__setattr__(self, 'wide_colour', colour)
        if self.wide_colour and (self.voicing != 'wide' or self.pick_model != 'fixed'):
            raise ValueError('wide_colour requires wide_pick with fixed pick_model')
        if type(self.linked_stops) is not bool or (self.linked_stops and (
                self.voicing not in ('round','wide') or not self.damp_replucks)):
            raise ValueError('linked_stops needs a round or wide voice with damp_replucks')
        _control('wire_response', self.wire_response, 0., 1.)
        _control('flatwound_bloom', self.flatwound_bloom, 0., 1.)
        _control('upper_balance', self.upper_balance, 0., 1.)
        _control('plain_response', self.plain_response, 0., 1.)
        _control('fret_colour', self.fret_colour, 0., 1.)
        _control('trill_response', self.trill_response, 0., 1.)
        _control('partial_beats', self.partial_beats, 0., 1.)
        _control('pick_decay', self.pick_decay, 0., 1.)
        _control('pick_rounding', self.pick_rounding, 0., 1.)
        if self.pick_rounding and self.pick_model != 'dual':
            raise ValueError('pick_rounding requires dual pick_model')
        if self.pick_decay and self.pick_model != 'dual':
            raise ValueError('pick_decay requires dual pick_model')
        if self.partial_beats and (self.pick_model != 'dual' or self.bridge_only or self.neck_only
                                   or not self.polarization):
            raise ValueError('partial_beats requires dual_pick with both pickups and polarization')
        if self.trill_response and not self.linked_stops:
            raise ValueError('trill_response requires linked_stops')
        if self.fret_colour and (self.pick_model != 'dual' or self.bridge_only or self.neck_only
                                 or not self.linked_stops):
            raise ValueError('fret_colour requires linked_stops and dual_pick with both pickups')
        if self.plain_response and (self.pick_model != 'dual' or self.bridge_only or self.neck_only):
            raise ValueError('plain_response requires dual_pick with both pickups')
        if self.upper_balance and (self.pick_model != 'dual' or self.bridge_only or self.neck_only):
            raise ValueError('upper_balance requires dual_pick with both pickups')
        if self.flatwound_bloom and self.voicing != 'flatwound':
            raise ValueError('flatwound_bloom requires flatwound voicing')
        if not isinstance(self.pick_envelopes, (list, tuple)) or len(self.pick_envelopes) not in (0, 6):
            raise ValueError('pick_envelopes requires six string tables')
        if self.pick_envelopes:
            if self.pick_model != 'dual':
                raise ValueError('pick_envelopes requires dual_pick')
            tables = tuple(_partial_gain_points(rows, name='pick_envelopes') for rows in self.pick_envelopes)
            object.__setattr__(self, 'pick_envelopes', tables if any(tables) else ())
        else:
            object.__setattr__(self, 'pick_envelopes', ())
        object.__setattr__(self, 'bridge_attack', _control('bridge_attack', self.bridge_attack, 0., 1.))
        if self.bridge_attack and not self.bridge_only:
            raise ValueError('bridge_attack requires bridge_only')
        rows = self.pick_treble
        if not isinstance(rows, (tuple, list)) or len(rows) not in (0, 6):
            raise ValueError('pick_treble requires six string rows')
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) not in (0, 4):
                raise ValueError('pick_treble needs four values or an empty row')
            for db in row:
                _control('pick_treble', db, -12., 6.)
        if rows and self.pick_model != 'dual':
            raise ValueError('pick_treble requires dual_pick')
        object.__setattr__(self, 'pick_treble', tuple(tuple(map(float, r)) for r in rows) if any(rows) else ())
        if not isinstance(self.fret_losses, (list, tuple)):
            raise ValueError('fret_losses must be a sequence')
        losses = {}
        for row in self.fret_losses:
            if not isinstance(row, (tuple, list)) or len(row) != 8:
                raise ValueError('fret_losses needs string, fret and six loss rates')
            wire, fret, *values = row
            if (type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int
                    or not 0 <= fret <= 24 or (wire, fret) in losses):
                raise ValueError('fret_losses needs distinct positions on strings 1..6 and frets 0..24')
            losses[wire, fret] = (wire, fret, *(_control('fret_losses', x, -8., 14.) for x in values))
        if losses and (self.pick_model != 'dual' or not self.length_loss):
            raise ValueError('fret_losses requires dual_pick with length_loss')
        object.__setattr__(self, 'fret_losses', tuple(losses.values()))
        rows = self.pickup_balance
        if not isinstance(rows, (tuple, list)) or len(rows) not in (0, 6):
            raise ValueError('pickup_balance requires six string rows')
        balance = []
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) not in (0, 10):
                raise ValueError('pickup_balance needs ten gains or an empty row')
            balance.append(tuple(_control('pickup_balance', x, -10., 10.) for x in row))
        if rows and self.pick_model != 'dual':
            raise ValueError('pickup_balance requires dual_pick')
        object.__setattr__(self, 'pickup_balance', tuple(balance) if any(map(any, balance)) else ())
        if self.bridge_profile not in ('standard', 'warm'):
            raise ValueError('bridge_profile must be standard or warm')
        if self.bridge_profile != 'standard' and not self.bridge_only:
            raise ValueError('bridge_profile requires bridge_only')
        object.__setattr__(self, 'fret_excitation', _control('fret_excitation', self.fret_excitation, 0., 1.))
        if self.fret_excitation and not (self.linked_stops and self.bridge_profile == 'warm'):
            raise ValueError('fret_excitation requires linked_stops and warm bridge_profile')
        object.__setattr__(self, 'pull_off_level', _control('pull_off_level', self.pull_off_level, 0., 1.))
        if self.pull_off_level and not (self.linked_stops and self.pick_model == 'dual'):
            raise ValueError('pull_off_level requires linked_stops and dual pick_model')
        if self.bridge_attack and self.pick_envelopes and self.pick_envelopes[0]:
            raise ValueError('bridge_attack conflicts with an explicit high E pick envelope')
        if self.wire_response and self.pick_model != 'flex':
            raise ValueError('wire_response requires flex_pick')
        if self.pick_model not in ('fixed', 'flex', 'dual'):
            raise ValueError('pick_model must be fixed, flex or dual')
        if self.pick_model == 'dual' and self.voicing != 'wide':
            raise ValueError('dual pick_model requires wide voicing')
        if type(self.neck_only) is not bool or (self.neck_only and self.pick_model != 'dual'):
            raise ValueError('neck_only must be boolean and requires dual pick_model')
        if not isinstance(self.neck_profile, str) or self.neck_profile not in dual_pickup.NECK_PROFILES:
            raise ValueError('invalid neck_profile')
        if not self.neck_only and self.neck_profile != 'standard':
            raise ValueError('neck_profile requires neck_only')
        if type(self.bridge_only) is not bool or (self.bridge_only and (self.neck_only or self.pick_model != 'dual')):
            raise ValueError('bridge_only requires dual pick_model and neck_only=False')
        response = self.fret_response
        if isinstance(response, (tuple, list)):
            if len(response) != 2:
                raise ValueError('fret_response requires two strengths or one shared strength')
            up, down = (_control('fret_response', x, 0., 1.) for x in response)
            response = up if up == down else (up, down)
        else:
            response = _control('fret_response', response, 0., 1.)
        if response and (self.pick_model != 'dual' or not self.linked_stops):
            raise ValueError('fret_response requires dual pick_model and linked_stops')
        object.__setattr__(self, 'fret_response', response)
        for key in ('pick_softness', 'pick_focus', 'length_loss', 'wire_dispersion', 'wound_loss', 'b_string_loss'):
            value = _control(key, getattr(self, key), 0., 1.)
            if value and self.pick_model != 'dual':
                raise ValueError(f'{key} requires dual pick_model')
            object.__setattr__(self, key, value)
        if self.b_string_loss and not self.length_loss:
            raise ValueError('b_string_loss requires length_loss')
        if self.wound_loss and not self.length_loss:
            raise ValueError('wound_loss requires length_loss')
        object.__setattr__(self, 'pick_lead', _control('pick_lead', self.pick_lead, 0., electric_launch.MAX_LEAD))
        if (self.pick_model == 'flex' or self.pick_lead) and self.voicing not in ('round', 'wide'):
            raise ValueError('flex and pick_lead require round or wide voicing')
        if isinstance(self.layout, Mapping):
            try:
                object.__setattr__(self, 'layout', PickupLayout(**self.layout))
            except TypeError as exc:
                raise ValueError('invalid pickup layout') from exc
        if self.layout is not None and (not isinstance(self.layout, PickupLayout) or self.pick_model != 'flex'):
            raise ValueError('pickup layout requires a flex model and a PickupLayout or mapping')
        if self.sympathetic_model not in ('standard', 'extended'):
            raise ValueError('sympathetic_model must be standard or extended')
        if self.sympathetic_model == 'extended' and self.voicing not in ('round','wide'):
            raise ValueError('extended sympathetic_model needs a round or wide pickup')
        object.__setattr__(self, 'harmonic_motion', _control('harmonic_motion', self.harmonic_motion, 0., 1.))
        if self.harmonic_motion and self.voicing not in ('round','wide'):
            raise ValueError('harmonic_motion requires round or wide voicing')
        object.__setattr__(self, 'pick_return', _control('pick_return', self.pick_return, 0., 1.))
        if self.pick_return and (self.voicing not in ('nickel', 'round','wide') or not self.damp_replucks):
            raise ValueError('pick_return requires nickel, round or wide with damp_replucks enabled')
        if self.palm_timing not in ('fret', 'gate') or (self.palm_timing == 'gate' and self.voicing != 'nickel'):
            raise ValueError('palm_timing must be fret or, for nickel voicing, gate')
        object.__setattr__(self, 'treble_sustain', _control('treble_sustain', self.treble_sustain, 0., 1.))
        if self.treble_sustain and self.voicing != 'nickel':
            raise ValueError('treble_sustain requires nickel voicing')
        if self.palm_model not in ('waveguide', 'contact'):
            raise ValueError('palm_model must be waveguide or contact')
        object.__setattr__(self, 'palm_pressure', _control('palm_pressure', self.palm_pressure, .2, 4.))
        if self.palm_model == 'waveguide' and self.palm_pressure != 1.:
            raise ValueError('palm_pressure requires the contact model')
        if self.voicing not in ('standard', 'flatwound', 'nickel', 'round','wide'):
            raise ValueError('voicing must be standard, flatwound, nickel, round or wide')
        if self.voicing in ('round','wide'):
            if self.pickup != 'middle':
                raise ValueError('round and wide voicings require middle pickup')
            if self.response is not None or self.fret_damping:
                raise ValueError('round and wide voicings supply their own response and fret damping')
        if self.voicing == 'nickel':
            if self.pickup != 'neck' or self.palm_model != 'contact':
                raise ValueError('nickel voicing requires neck pickup and contact damping')
            if self.response is not None or self.fret_damping:
                raise ValueError('nickel voicing supplies its own response and fret damping')
        if self.voicing == 'flatwound' and self.pickup != 'bridge':
            raise ValueError('flatwound voicing requires bridge pickup')
        if not isinstance(self.amplified, bool):
            raise ValueError('amplified must be boolean')
        object.__setattr__(self, 'drive_stage', self._chain().drive_stage)
        if isinstance(self.response, Mapping):
            try:
                object.__setattr__(self, 'response', CoilResponse(**self.response))
            except TypeError as exc:
                raise ValueError('invalid CoilResponse fields') from exc
        if self.response is not None and not isinstance(self.response, CoilResponse):
            raise ValueError('response must be a CoilResponse')
        for key in ('pickup_position', 'pick_position'):
            if getattr(self, key) is not None:
                object.__setattr__(self, key, _control(key, getattr(self, key), .01, .5))
        for key, lo, hi in (('pick_hardness', 0., 1.), ('attack_colour', 0., 2.), ('sustain', .1, 5.),
                            ('contact', 0., 2.), ('fret_damping', 0., 1.),
                            ('polarization', 0., .8), ('pitch_attack', 0., 60.), ('pick_noise', 0., 2.),
                            ('release', .001, 3.), ('level', 0., 4.), ('drive', 0., 1.), ('tone', 0., 1.)):
            object.__setattr__(self, key, _control(key, getattr(self, key), lo, hi))

    def to_spec(self):
        spec = super().to_spec()
        if not self.wide_colour:
            spec.pop('wide_colour')
        if not self.mode_beating:
            spec.pop('mode_beating')
        if not self.wide_decay:
            spec.pop('wide_decay')
        if not self.linked_stops:
            spec.pop('linked_stops')
        if not self.match_fret_level:
            spec.pop('match_fret_level')
        if not self.fret_contact:
            spec.pop('fret_contact')
        if not self.rhythm_body:
            spec.pop('rhythm_body')
        if not self.fret_response:
            spec.pop('fret_response')
        if not self.neck_only:
            spec.pop('neck_only')
        if self.neck_profile == 'standard':
            spec.pop('neck_profile')
        if not self.bridge_only:
            spec.pop('bridge_only')
        if not self.wire_response:
            spec.pop('wire_response')
        if not self.flatwound_bloom:
            spec.pop('flatwound_bloom')
        if not self.upper_balance:
            spec.pop('upper_balance')
        if not self.plain_response:
            spec.pop('plain_response')
        if not self.fret_colour:
            spec.pop('fret_colour')
        if not self.partial_beats:
            spec.pop('partial_beats')
        if not self.pick_decay:
            spec.pop('pick_decay')
        if not self.pick_rounding:
            spec.pop('pick_rounding')
        if not self.trill_response:
            spec.pop('trill_response')
        if not self.bridge_attack:
            spec.pop('bridge_attack')
        if self.bridge_profile == 'standard':
            spec.pop('bridge_profile')
        if not self.fret_excitation:
            spec.pop('fret_excitation')
        if not self.pull_off_level:
            spec.pop('pull_off_level')
        if not self.pick_envelopes:
            spec.pop('pick_envelopes')
        if not self.pick_treble:
            spec.pop('pick_treble')
        if not self.fret_losses:
            spec.pop('fret_losses')
        if not self.pickup_balance:
            spec.pop('pickup_balance')
        for key in ('pick_softness', 'pick_focus', 'length_loss', 'wire_dispersion', 'wound_loss', 'b_string_loss'):
            if not getattr(self, key):
                spec.pop(key)
        if self.pick_model == 'fixed':
            spec.pop('pick_model')
        if not self.pick_lead:
            spec.pop('pick_lead')
        if self.layout is not None:
            spec['layout'] = asdict(self.layout)
        else:
            spec.pop('layout')
        if not self.sympathetic:
            spec.pop('sympathetic')
        if self.sympathetic_model == 'standard':
            spec.pop('sympathetic_model')
        if not self.pick_return:
            spec.pop('pick_return')
        if not self.harmonic_motion:
            spec.pop('harmonic_motion')
        if self.palm_timing == 'fret':
            spec.pop('palm_timing')
        if self.treble_sustain == 0.:
            spec.pop('treble_sustain')
        if self.palm_model == 'waveguide':
            spec.pop('palm_model')
        if self.palm_pressure == 1.:
            spec.pop('palm_pressure')
        if self.voicing == 'standard':
            spec.pop('voicing')
        if self.drive_stage is not None:
            spec['drive_stage'] = self.drive_stage.to_spec()
        if self.response is not None:
            spec['response'] = asdict(self.response)
        else:
            spec.pop('response')
        return spec

    def release_time(self):
        return self.release

    def sounding_gate(self, params, duration):
        if 'palm_span' not in params:
            return duration
        if self.voicing != 'nickel' or not params.get('palm_mute') or params.get('string') is None:
            raise ValueError('palm_span requires an explicitly strung, muted nickel note')
        if 'palm_close' in params or 'mute_decay' in params or params.get('palm_timing', 'gate') != 'gate':
            raise ValueError('palm_span needs gate timing without palm_close or mute_decay')
        return _control('palm_span', params['palm_span'], .01, 3.)

    def release_time_for(self, params):
        return self.release + self.sounding_gate(params, 0.)

    def choke_group_for(self, pitch, params):
        return _string_group(params.get('string')) if self.damp_replucks else None

    def inserts(self) -> tuple[Effect, ...]:
        chain = self._chain().inserts()
        if not self.rhythm_body:
            return chain
        # Guitar-TECHS P1 low triads. Restore the string midrange before
        # clipping mixes the partials. Keep both DI and amp paths identical.
        return (chain[0],
                Filter(kind='peak', cutoff=1020., q=1.05, gain_db=9.*self.rhythm_body),
                Filter(kind='highshelf', cutoff=1900., q=.707, gain_db=-10.*self.rhythm_body),
                *chain[1:])

    def lead_time(self) -> float:
        return self.pick_lead

    def voice_with_lead(self, v, ctx, rng):
        # Consume the main voice's random numbers first. Toggling preparation
        # cannot change a partial, a bend, the note duration or the release.
        y = self.voice(v, ctx, rng)
        params = v.params
        length = _control('pick_lead', params.get('pick_lead', self.pick_lead), 0., self.pick_lead)
        contact = params.get('contact', self.contact)
        if not (length and contact and v.vel) or params.get('legato') or params.get('palm_mute'):
            return None, y
        wire = params.get('string', next((k+1 for k, note in enumerate(OPEN) if note <= v.pitch), 6))-1
        segment = y[:ctx.samples(.055)]
        if not len(segment):
            return None, y
        level = contact * np.sqrt(np.mean(segment**2))
        lead = electric_launch.preparation(ctx.samples(length), ctx.sr, v.freq, wire,
                                             self.voicing == 'wide', rng, level, focus=self.pick_focus)
        return lead, y

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        params = v.params
        if 'palm_span' in params:
            params = {**params, 'palm_timing': params.get('palm_timing', 'gate')}
            v = replace(v, dur=self.sounding_gate(params, v.dur), params=params)
        string = params.get('string', next((k+1 for k, note in enumerate(OPEN) if note <= v.pitch), 6))
        if isinstance(string, bool) or not isinstance(string, int) or not 1 <= string <= 6:
            raise ValueError('string must be an integer from 1 to 6')
        i = string-1
        level_db = None
        if 'fret_level_db' in params:
            if not self.linked_stops or not isinstance(v, LinkedPluck) or v.incoming is None:
                raise ValueError('fret_level_db needs an incoming linked note')
            level_db = _control('fret_level_db', params['fret_level_db'], -24., 6.)
        scale = fret_scale(v.pitch, string)
        pickup = PICKUPS.index(self.pickup)
        pick = self.pick_position
        if 'pick_position' in params:
            pick = _control('pick_position', params['pick_position'], .01, .5)
        hardness = _control('pick_hardness', params.get('pick_hardness', self.pick_hardness), 0., 1.)
        contact = _control('contact', params.get('contact', self.contact), 0., 2.)
        strength_db_scale = self.flatwound_bloom
        if 'flatwound_bloom' in params:
            if self.voicing != 'flatwound':
                raise ValueError('flatwound_bloom requires flatwound voicing')
            strength_db_scale = _control('flatwound_bloom', params['flatwound_bloom'], 0., 1.)
        if 'palm_pressure' in params and (self.palm_model != 'contact' or not params.get('palm_mute', False)):
            raise ValueError('palm_pressure requires a contact palm mute')
        if 'palm_close' in params and (self.voicing != 'nickel' or not params.get('palm_mute', False)):
            raise ValueError('palm_close requires a muted nickel note')
        if 'palm_timing' in params and (self.voicing != 'nickel' or not params.get('palm_mute', False)):
            raise ValueError('palm_timing requires a muted nickel note')
        if self.voicing == 'nickel':
            controls = ('mute_loss_tilt', 'mute_rise', 'mute_decay', 'mute_brightness')
            if not params.get('palm_mute', False) and any(key in params for key in controls):
                raise ValueError('mute controls require palm_mute=True')
            return neck_voice(self, v, ctx, rng, i, scale, pick, hardness, contact)
        if params.get('palm_mute', False):
            if self.palm_model == 'contact':
                return palm_voice(self, v, ctx, rng, i, scale, pick, hardness, contact)
            # Preserve the calibrated palm contact controls on the waveguide.
            pos = self.pickup_position or (.06, .17, .27)[pickup]
            pos = min(.94*scale, pos)
            width = min(.04, 1.8*min(pos, scale-pos))
            muted = ElectricGuitar(amplified=False, pickup=self.pickup, pickup_width=width, pickup_position=pos,
                                   fretting=True, level=self.level, release=self.release,
                                   pick_position=pick or .15, brightness=hardness)
            y = muted.voice(v, ctx, rng)
            return flatwound_load(y, i, ctx.sr) if self.voicing == 'flatwound' else y
        if any(key in params for key in ('mute_loss_tilt', 'mute_rise', 'mute_decay', 'mute_brightness')):
            raise ValueError('mute controls require palm_mute=True')
        legato = bool(params.get('legato', False))
        gate = ctx.samples(v.dur)
        incoming = v.incoming if self.linked_stops and isinstance(v, LinkedPluck) else None
        outgoing = v.outgoing if self.linked_stops and isinstance(v, LinkedPluck) else None
        if outgoing is not None:
            gate = max(gate, outgoing.offset + outgoing.length)
            outgoing.previous_pitch = v.pitch
        n = gate+ctx.samples(self.release)
        t = np.arange(n)/ctx.sr
        curve = pitch_curve(params, n, ctx.sr, vibrato_shape='push', rng=rng)
        if curve is None:
            curve = np.zeros(n)
        if not legato:
            stretch = 1.
            if self.wire_response:
                # The same displacement stretches a shorter speaking length more.
                base = (.31, .19, .29, .20, .17, .42) if self.voicing == 'wide' else (.27, .49, .59, .24, .33, .30)
                target = min(1.7, base[i] * (.68 + .32/scale**2))
                stretch += self.wire_response * (target - 1.)
            curve += (.01*self.pitch_attack*v.vel)*stretch*np.exp(-t/.075)
        ratio = np.exp2(curve/12.)
        if not np.isfinite(ratio).all() or np.any(ratio <= 0):
            raise ValueError('invalid pitch curve')
        # Integrate frequency, leaving loss and contact time on the original clock.
        phase = np.cumsum(ratio)*(2*np.pi*v.freq/ctx.sr)
        h = np.arange(1., 57.)
        wide = self.voicing == 'wide'
        rounded = wide or self.voicing == 'round'
        stiffness = round_pick.STIFFNESS if rounded else STIFFNESS
        b = (round_pick.WIDE_STIFFNESS if wide else stiffness)[i]/scale**2
        motion = self.harmonic_motion
        if motion:
            correction = -.17865+.00695*(1./scale-1.) if wide else .41483-.14228*(1./scale-1.)
            b *= 1.+motion*correction
            angle, slip, speed = round_pick.motion(h, 1./scale, wide=wide)
            relax = -np.expm1(-t/(.09393 if wide else .1151))
        if 'stiffness' in params:
            b = _control('stiffness', params['stiffness'], 0., .01)
        elif self.wire_dispersion:
            b *= 1. + self.wire_dispersion * (dual_pickup.DISPERSION[i] - 1.)
        mode = h*np.sqrt((1.+b*h*h)/(1.+b))
        touch = hardness-.7+.32*(v.vel-.75)-.28*legato
        profile = self.response
        if profile == CoilResponse():
            profile = None
        if rounded:
            model = round_pick.wide_modes if wide else round_pick.modes
            if self.pick_model == 'dual':
                gain, slope, lift, tau = dual_pickup.modes(
                    i, h, 1./scale, v.freq, self.pickup_position, pick, touch, neck_only=self.neck_only,
                    neck_profile=self.neck_profile, bridge_only=self.bridge_only, bridge_profile=self.bridge_profile
                )
                if self.pickup_balance and self.pickup_balance[i]:
                    # Preserve the modal norm feeding the pickup load and pedal.
                    norm = np.linalg.norm(gain)
                    gain[:10] *= 10.**(np.asarray(self.pickup_balance[i])/20.)
                    gain *= norm/max(np.linalg.norm(gain), 1.e-10)
            elif self.layout is None:
                gain, slope, lift, tau = model(i, h, 1./scale, v.freq, self.pickup_position, pick, touch)
            else:
                gain, slope, lift, tau = model(i, h, 1./scale, v.freq, None, None, touch)
            colour = self.wide_colour[i] if isinstance(self.wide_colour, tuple) else self.wide_colour
            if colour:
                gain *= round_pick.wide_colour(i, mode*v.freq, colour)
            edge = np.zeros_like(gain)
        else:
            db, slope, lift, tau = mode_parameters(_PARAMS, i, pickup, 1./scale, h, v.freq,
                                                   pick=pick, position=self.pickup_position)
            db += 5.5*touch*np.log2(h)
            if profile is not None:
                colour, primary, secondary = profile.factors(v.freq, 1./scale, v.vel, h, v.freq*mode)
                db += colour
                late = self.fret_damping*_late_loss(t, i, scale)/self.sustain
            # Signs follow the two geometric combs.
            magnet = self.pickup_position or (_PARAMS[pickup]+_PARAMS[3]*(i-2.5)*(pickup == 0))
            point = pick or (_PARAMS[4]+_PARAMS[5]*(i-2.5))
            signs = np.sin(np.pi*h*min(.965, magnet/scale))*np.sin(np.pi*h*min(.92, point/scale**_PARAMS[6]))
            gain = np.copysign(10.**(db/20.), signs)
            gain /= np.linalg.norm(gain)
            edge = _wire_contact(i, v.freq*mode, signs, hardness)*contact*(not legato)
        if incoming is not None and self.fret_response:
            interval = v.pitch-incoming.previous_pitch
            strength = self.fret_response
            if isinstance(strength, tuple):
                strength = strength[0 if interval > 0 else 1]
            if strength:
                gain = dual_pickup.fret_gains(gain, h, 1./scale, interval, strength, pick,
                                              neck_profile=self.neck_profile, bridge_only=self.bridge_only)
        if incoming is not None and self.fret_excitation:
            gain = dual_pickup.fret_excitation(gain, i, h, v.pitch-incoming.previous_pitch,
                                               self.fret_excitation, 1./scale)
        if self.upper_balance and i < 2 and v.pitch > 64:
            gain = dual_pickup.upper_balance(gain, i, v.pitch, hardness, self.upper_balance)
        edge_time = np.exp(-17.*t)
        lift *= self.attack_colour*(.23 if legato else 1.)
        slow = slope/self.sustain
        if self.plain_response and i < 3 and not legato and incoming is None:
            gain, losses_db = dual_pickup.plain_response(i, gain, hardness, self.plain_response)
            slow[:6] += losses_db[:len(slow)]/self.sustain
        if self.fret_colour and i < 3 and incoming is not None:
            gain, losses_db = dual_pickup.fret_colour(i, gain, v.pitch < incoming.previous_pitch, self.fret_colour)
            slow[:6] += losses_db[:len(slow)]/self.sustain
        decay_shape = self.wide_decay if i < 3 else 0.
        if decay_shape:
            # Differential losses in dB/s on the plain strings. Ease back
            # to the original decay rate between 400 and 500 ms.
            loss_delta = np.array([0., 2.8, 3.2, -3.4, -4., -3., -6., -5.3])
            loss_delta = np.maximum(loss_delta, -.65*slope[:8])
            ramp = np.clip(t-.4, 0., .1)
            decay_clock = decay_shape*(np.minimum(t, .5)-5.*ramp**2)/self.sustain
        position = (i+1, v.pitch-OPEN[i])
        losses = next((r[2:] for r in self.fret_losses if r[:2] == position), ())
        plain = self.b_string_loss if i == 1 else 0.
        if self.length_loss:
            late_rate = dual_pickup.settled_loss(i, h, 1./scale, wound_loss=self.wound_loss)
            change_rate = (late_rate - slope) * self.length_loss / self.sustain
            elapsed = dual_pickup.loss_clock(t)
            if plain:
                settled = slope + self.length_loss * (late_rate - slope)
                extra = dual_pickup.b_string_loss(mode*v.freq, 1./scale, slope, settled)
                clock = dual_pickup.b_string_clock(t) * (plain/self.sustain)
            if losses:
                # Bound the correction at both ends of the loss transition.
                floor = np.minimum(slow, slow+change_rate)
                if plain:
                    floor = floor + extra*(plain/self.sustain)
                nloss = min(len(h), len(losses))
                local = np.maximum(np.asarray(losses[:nloss])/self.sustain, -.8*floor[:nloss])
                held = np.clip(t-.2, 0., 2.6)
        onset = np.exp(-t/tau)
        bloom = strength_db_scale and not legato and incoming is None
        if bloom:
            # Effective upper-mode losses on Guitar-TECHS P1 major chords.
            bloom_weight = np.clip((mode*v.freq-850.)/500., 0., 1.)
            # High E and G already have a pronounced initial attack.
            early = (0., 3., .5, 3., 2., 2.)[i]
            crest = (3., 4., 3., 4., 3., 3.)[i]
            bloom_db = np.interp(t, (0., .035, .12, .32, .5), (0., early, crest, 1.3, 0.))
            bloom_db *= (np.log(10.)/20.)*strength_db_scale
        flex = self.pick_model == 'flex'
        softness = self.pick_softness if not legato else 0.
        table = self.pick_envelopes[i] if self.pick_envelopes and not legato and incoming is None else ()
        if self.bridge_attack and i == 0 and not legato and incoming is None:
            table = dual_pickup.high_e_attack(self.bridge_attack, v.freq)
        pluck = np.asarray(table) if table else None
        treble = self.pick_treble[i] if self.pick_treble and not legato and incoming is None else ()
        if treble:
            # Keep the contact noise separate. Return to the unmodified
            # long-term string response outside the observed interval.
            shelf = np.clip((mode*v.freq-1900.)/600., 0., 1.)
            curve_db = np.interp(t, (0., .05, .14, .295, .405, .8), (0., *treble, 0.))
        if softness:
            attack_db, held_db = dual_pickup.pick_edge(i, mode*v.freq)
            contact_decay = np.exp(-t/.13)
        moving_pick = flex or self.pick_model == 'dual'
        if moving_pick:
            twist, rotation, shift = electric_launch.differential(h, i, 1./scale, v.freq, wide)
            if 'stiffness' in params:
                rotation.fill(0.)
            movement = -np.expm1(-t/.084)
        if flex:
            level, decay, prompt = electric_launch.pressure(h, i, 1./scale, v.freq, wide)
            if self.layout is not None:
                delta, sign, loss, burst = self.layout.at(h, 1./scale, v.freq, wide, self.pickup_position, pick)
                # Keep the original overall string level when changing pickups.
                factor = sign*10.**(delta/20.)
                gain *= factor*(np.linalg.norm(gain)/max(np.linalg.norm(gain*factor), 1.e-10))
                decay += loss
                prompt += burst
            # Bound extrapolation beyond the fitted half-second. The original
            # long-term decay remains in force on held notes.
            loss_clock = np.minimum(t, .44)/self.sustain
            decay = np.maximum(decay, -.7*slope)
            release = np.exp(-t/.065)*self.attack_colour*(.23 if legato else 1.)
            if self.wire_response:
                start_db, late_db = electric_launch.treble(i, mode*v.freq, wide)
                settle = -np.expm1(-t/(.16*self.sustain))
        leaving = arriving = None
        if self.fret_contact and outgoing is not None:
            # Ease off high modes as the fingertip reaches the next fret.
            lead = min(round(.032*ctx.sr), outgoing.offset//2)
            begin = outgoing.offset-lead
            u = np.clip(np.arange(lead+outgoing.length)/max(1, lead), 0., 1.)
            leaving = self.fret_contact*u*u*(3.-2.*u)
            release_db = np.interp(mode*v.freq, (480., 900., 1600., 2700., 6000.),
                                   (0., -.4, -1.2, -3., 0.))
        if self.fret_contact and incoming is not None:
            descending = v.pitch < incoming.previous_pitch
            change_db = dual_pickup.fret_damping(i, mode*v.freq, descending, neck_only=self.neck_only)
            arriving = self.fret_contact*np.exp(-t/.11)
        y = np.zeros(n)
        rounding = None
        if self.pick_rounding and not legato and incoming is None:
            # Keep each string on its own attack clock during a strum.
            # Change modal weights without introducing filter phase shifts.
            u = np.clip((t[:ctx.samples(.16)]-.035)/.125, 0., 1.)
            rounding = self.pick_rounding*(1.-u*u*(3.-2.*u))
            depth = np.interp(mode*v.freq, (300., 600., 1200., 2200., 4000.), (0., 2., 6., 6., 2.))
        for k, m in enumerate(mode):
            freq = v.freq*m
            if freq > 12500. or abs(gain[k])+abs(edge[k]) < 1e-5:
                continue
            # Smoothly drop partials as a bend carries them near Nyquist.
            ceiling = np.clip((.47-freq*ratio/ctx.sr)/.07, 0., 1.)
            theta = m*phase+rng.normal(0., .085-.05*motion)
            if motion:
                theta += motion*(angle[k]+speed[k]*t+slip[k]*relax)
                if moving_pick and k < 15:
                    theta += motion*(twist[k]+rotation[k]*t+shift[k]*movement)
            # Preserve polarity through pickup nodes and carry both
            # polarizations forward, including slide and dispersion.
            sign = np.pi if gain[k] < 0 else 0.
            prior = incoming.electric_modes.get(k) if incoming is not None else None
            if prior is not None:
                theta += prior[0] - sign - theta[0]
            wave = np.sin(theta)
            if rounding is not None and depth[k]:
                factor = np.exp((-np.log(10.)/20.)*depth[k]*rounding)
                wave[:len(factor)] *= factor
            if outgoing is not None:
                saved = (theta[outgoing.offset] + sign) % (2*np.pi)
                outgoing.electric_modes[k] = (saved, 0., 1.)
            if self.polarization:
                detune = 2.**(rng.uniform(-1.6, 1.6)/1200.)
                cross = rng.uniform(-np.pi, np.pi)
                strength = self.polarization
                beating = self.mode_beating
                if self.partial_beats and i < 3 and k in (2, 3):
                    target = dual_pickup.partial_split(i, v.pitch-OPEN[i], k+1)
                    if target:
                        strength += self.partial_beats*max(0., target-strength)
                        beating = max(beating, self.partial_beats*min(1., target/.12))
                if prior is not None:
                    detune = prior[2]
                    cross = prior[1] - sign - theta[0]*detune
                elif beating and k < 8:
                    detune = round_pick.split_ratio(i, k+1, freq, detune, beating)
                if outgoing is not None:
                    secondary = (theta[outgoing.offset]*detune + cross + sign) % (2*np.pi)
                    outgoing.electric_modes[k] = (saved, secondary, detune)
                other = strength*np.sin(theta*detune+cross)
                if rounding is not None and depth[k]:
                    other[:len(factor)] *= factor
            if bloom and bloom_weight[k]:
                factor = np.exp(bloom_weight[k]*bloom_db)
                wave *= factor
                if self.polarization:
                    other *= factor
            if profile is None:
                if self.polarization:
                    wave += other
                decay_db = slow[k]*t
                if decay_shape and 0 < k < 8:
                    decay_db += loss_delta[k]*decay_clock
                if self.length_loss:
                    decay_db += change_rate[k]*elapsed
                    if plain:
                        decay_db += extra[k]*clock
                    if losses and k < nloss:
                        decay_db += local[k]*held
                envelope = np.exp((np.log(10.)/20.)*(lift[k]*onset-decay_db))
                if softness:
                    change = held_db[k] + (attack_db[k]-held_db[k])*contact_decay
                    envelope *= np.exp((np.log(10.)/20.)*softness*change)
                if flex and (k < 15 or self.layout is not None):
                    delta = level[k]-decay[k]*loss_clock+prompt[k]*release
                    envelope *= np.exp((np.log(10.)/20.)*delta)
                if self.wire_response and (start_db[k] or late_db[k]):
                    change = start_db[k] + (late_db[k] - start_db[k])*settle
                    envelope *= np.exp((np.log(10.)/20.)*self.wire_response*change)
                if pluck is not None and k+1 < pluck.shape[1]:
                    envelope *= np.interp(t, pluck[:, 0], pluck[:, k+1])
                if treble and shelf[k]:
                    envelope *= np.exp((np.log(10.)/20.)*shelf[k]*curve_db)
                if leaving is not None and release_db[k]:
                    envelope[begin:begin+len(leaving)] *= 10.**(release_db[k]*leaving/20.)
                if arriving is not None and change_db[k]:
                    envelope[:len(arriving)] *= 10.**(change_db[k]*arriving/20.)
                y += (gain[k]*envelope+edge[k]*edge_time)*wave*ceiling
            else:
                # Scale integrated losses, including the fret correction.
                # The short wire contact keeps its own time constant.
                loss = slow[k]*t+late
                attack = lift[k]*onset
                unit = np.log(10.)/20.
                body = wave*np.exp(unit*(attack-loss/primary[k]))
                if self.polarization:
                    body += other*np.exp(unit*(attack-loss/secondary[k]))
                    wave += other
                y += (gain[k]*body+edge[k]*edge_time*wave)*ceiling
        if self.fret_damping and profile is None:
            y *= 10.**(-self.fret_damping*_late_loss(t, i, scale)/(20.*self.sustain))
        y *= 1.72*(.69 if legato else 1.)
        if rounded and not legato and self.pick_noise:
            noise = round_pick.contact_noise(n, ctx.sr, i, rng)
            y[:len(noise)] += self.pick_noise*contact*noise
        elif not legato and self.pick_noise:
            y += self.pick_noise*_pick_click(n, ctx.sr, rng)
            # Brief broadband friction ends with the stroke. No static
            # background from the recording chain enters the note.
            count = min(n, ctx.samples(.048))
            if count:
                scrape = filt(rng.normal(size=count), 'highpass', 1700., ctx.sr, .65)
                strength = .68 if i < 4 else .35
                y[:count] += self.pick_noise*strength*scrape*np.exp(-t[:count]/.008)
        if self.voicing == 'flatwound':
            y = flatwound_load(y, i, ctx.sr)
        sound = self.level*vel_gain(v.vel)*y*_gate(gate, n, ctx.sr, self.release)
        if self.pick_decay and not legato and incoming is None:
            # Keep the pick transient intact. Let the fast component die
            # on each string's own clock before mixing into the shared amp.
            loss = -np.expm1(-np.maximum(t-.022, 0.)/.14)
            sound *= np.exp((-8.*np.log(10.)/20.)*self.pick_decay*loss)
        if incoming is not None:
            target = .94 if v.pitch > incoming.previous_pitch else .70
            if self.pull_off_level and v.pitch < incoming.previous_pitch:
                target = dual_pickup.pull_off_gain(i, v.pitch-OPEN[i], incoming.previous_pitch-v.pitch,
                                                   self.pull_off_level)
            floor = .44
            if self.trill_response and i < 3 and incoming.trill_returns >= 2 and level_db is None:
                # The wound strings retain more energy in rapid alternations.
                minimum = (.085, .09, .11)[i]
                floor += self.trill_response*(minimum-floor)
                if i == 2 and v.pitch > incoming.previous_pitch:
                    target += self.trill_response*.05
            incoming.arrive(sound, ctx.sr, v.vel, target, level_db=level_db,
                            gate=gate if self.match_fret_level else None, floor=floor)
            if self.fret_contact:
                tap = dual_pickup.fret_tap(i, ctx.sr, gate, descending)
                sound[:len(tap)] += self.fret_contact*incoming.rms*tap
        if outgoing is not None:
            outgoing.depart(sound, ctx.sr, match_level=self.match_fret_level)
        return sound
