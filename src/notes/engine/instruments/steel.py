"""Procedural steel-string acoustic guitar with touch-dependent radiation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from notes.engine.articulation import _string_group, pitch_curve
from notes.engine.base import Instrument, RenderContext, Voice
from notes.engine.dsp import filt
from notes.engine.hammer import _block_mode
from notes.engine.instruments.strings import _STANDARD_TUNING, _gate
from notes.engine.open_strings import validate_sympathetic
from notes.engine.pick_contact import MAX_LEAD, loading, pick_edge, preparation, release_contact
from notes.engine.registry import register_instrument
from notes.engine.steel import modes
from notes.engine.steel_link import LinkedPluck
from notes.engine.steel_motion import adjust_losses, finite_pluck, pitch_offset
from notes.engine.steel_sweep import response as sweep_response
from notes.engine.steel_voice import body_losses, coupling_clocks, voicing


def _check(name, x, low, high):
    if (isinstance(x, (bool, np.bool_)) or not isinstance(x, (float, int, np.integer, np.floating))
            or not low <= x <= high):
        raise ValueError(f'{name} must be finite in [{low}, {high}]')
    return float(x)


def _balance_modes(gain, offsets):
    """Apply relative readout changes without raising the group's total power."""
    if offsets and any(offsets):
        group = gain[:len(offsets)]
        norm = np.linalg.norm(group)
        group *= 10.**(np.array(offsets[:len(group)])/20.)
        group *= norm/max(np.linalg.norm(group), 1.e-15)


def _edge_controls(value, attack, body):
    pair = value if isinstance(value, (tuple, list)) else (value, value)
    if len(pair) != 2:
        raise ValueError('pick_edge needs a strength or a pair (partials, scrape)')
    amounts = tuple(_check('pick_edge', x, 0., 1.) for x in pair)
    if any(amounts) and (attack != 'prepared' or body != 'concert'):
        raise ValueError('pick_edge requires a prepared concert voice')
    return amounts


def _contact(n, sr, velocity, pitch, rng):
    """Friction at release plus air and soundboard motion from the hand.

    The low thud is an absolute excitation. Scaling it by string pressure
    loses the body almost completely on soft, high-fret notes.
    """
    out = np.zeros(n)
    m = min(n, int(.4*sr))
    if m < 2:
        return out
    t = np.arange(m)/sr
    soft = np.clip((.63-velocity)/.28, 0., 1.)
    hard = np.clip((velocity-.63)/.27, 0., 1.)
    treble = np.clip((pitch-48.)/24., 0., 1.)
    # Pressure amplitude, e-fold time and frequency, all analytic.
    air = .008+.015*soft+.008*hard
    top = .026+.009*soft+.022*hard
    delay = (.001+.009*(1.-soft)*(1.-.52*hard))*rng.uniform(.85, 1.15)
    u = np.maximum(0., t-delay)
    for f, gain, tau in ((104., air*1.23, .078), (190., top*1.21, .033), (278., .22*top, .016),
                         (351., .16*top, .012), (532., .13*top, .013)):
        phase = rng.uniform(-np.pi, np.pi)
        out[:m] += gain*rng.uniform(.75, 1.15)*np.exp(-u/tau)*np.sin(2*np.pi*f*u+phase)
    out[:m] *= 1.-np.exp(-u/.0013)
    scrape = filt(rng.normal(size=m), 'highpass', 1300., sr, .7)
    scrape = filt(scrape, 'lowpass', 3200.+5300.*velocity, sr, .7)
    strength = (.0012+.0017*(1.-soft)+.025*hard**2)*(.25+treble)
    # A light pre-contact precedes the much shorter release burst.
    rustle = .15*np.exp(-t/.008)+1.2*(1.-np.exp(-u/.0007))*np.exp(-u/.028)
    out[:m] += strength*scrape*(1.-np.exp(-t/.0007))*rustle
    return out*min(1., velocity/.35)


@register_instrument('steel_guitar')
@dataclass(frozen=True, kw_only=True)
class SteelGuitar(Instrument):
    """Six-string acoustic, standard tuning, string=1 is high E, 6 is low E.

    Velocity continuously changes modal balance and damping. pick_position
    measures distance from the bridge as a fraction of open string length.
    pick_hardness changes the upper partials independently of velocity.
    Both can be set per note. legato suppresses pick contact. Explicit
    string assignments damp the previous note on that string by default.
    Fitted range E2-C6, frets 0-20. The radiation curve is evaluated at
    the target note, so large slides do not track moving body resonances.

    attack='prepared' starts the main string motion on the score grid.
    A quiet hand contact precedes it in the mixer. pick_lead specifies
    its duration in seconds (0..0.045), also per note. None follows
    velocity. Per-note pick_level_db optionally sets the RMS of that
    contact relative to the first 100 ms of the main voice (-60..-10 dB).
    At the beginning of a score, the part before time zero is discarded.
    voice() returns just the main waveform.
    In the mixer, sympathetic (0..3) couples the bridge to idle strings.
    A note can silence additional strings via damp_strings=(6, 5).
    The responsive preset enables a finite picking region, revised string
    losses and pitch relaxation. tension and loss_amount also work per note.
    Per-note attack_cents (0..12) overrides the fast component only,
    before the tension multiplier. It needs a positive tension setting.
    With linked_stops=True consecutive events on the same numbered string
    pass their modal phases to a legato destination across gaps up to 25 ms.
    open_stiffness optionally specifies six dimensionless inharmonicity
    coefficients at fret zero, ordered high E through low E.
    """
    program: int | None = 25
    pick_position: float = .185
    pick_hardness: float = .5
    contact: float = 1.
    sustain: float = 1.
    polarization: float = .29
    release: float = .09
    damp_replucks: bool = True
    level: float = 1.
    attack: str = 'legacy'
    pick_lead: float | None = None
    sympathetic: float = 0.
    pluck_model: str = 'legacy'
    tension: float = 0.
    loss_amount: float = 0.
    linked_stops: bool = False
    body_model: str = 'standard'
    body_coupling: float | tuple[float, float, float] = 0.
    pick_edge: float | tuple[float, float] = 0.
    stereo_width: float = 0.
    open_stiffness: tuple[float, ...] = ()
    fret_losses: tuple[tuple[float, ...], ...] = ()
    strum_softness: float = 0.
    fret_balance: tuple[tuple[float, ...], ...] = ()
    peak_softening: float = 0.
    pull_off_damping: float = 0.
    legato_gap: float = .025
    hammer_on_db: float | tuple[float | None, ...] | None = None
    hammer_response: tuple[tuple[float, ...], ...] = ()
    match_fret_level: bool = False
    hammer_levels: tuple[tuple[int, int, int, float], ...] = ()
    upper_beating: float = 0.
    pick_spread: float = 0.
    upper_touch: float = 0.

    @classmethod
    def concert(cls, **overrides):
        """Responsive steel with register-dependent radiation and late decay.

        body_coupling (0..1) adds frequency-selective losses below 310 Hz,
        including upper partials of bass notes. Pass a triple to set the
        104 Hz air, 183 Hz plate and 208 Hz slow losses independently.
        Zero preserves earlier scores.
        pick_edge (0..1, also per note) balances early upper partials and
        pick scrape by string and touch. Supply a pair (partials, scrape)
        for independent amounts. Legato bypasses both adjustments.
        stereo_width adds a short stereo reflection path in the track
        mixer. 1 is close, 3 is wide, negative values mirror the pair.
        The direct voice stays mono.
        strum_softness (0..1) reduces the initial scrape on brush strokes.
        fret_losses rows hold (string, fret, H1 ... H10) extra dB/s.
        Only measured positions change, from 140 ms through 1.33 s.
        fret_balance rows hold (string, fret, H1 ... H10) in dB. The
        readout retains the combined modal power at the anchor time.
        peak_softening (0..1) rounds individual prominent upper partials
        on high notes, retaining weak overtones and the pick transient.
        upper_beating (0..1) increases the separation of the two vibration
        planes on upper strings. Linked stops inherit the detuning ratio.
        upper_touch (0..1, also per note) separates the first three strings' pitched attack
        from the pick scrape and the low air pulse. Legato bypasses it.
        pick_spread (0..100 microseconds, also per note) models a gradual
        string release. Left-hand legato bypasses this right-hand control.
        pull_off_damping (0..1) unloads the old stop and limits the
        energy of a descending left-hand note. A linked destination can
        specify fret_level_db instead of the automatic arrival level.
        legato_gap sets the longest gap in seconds that an explicit
        same-string legato may sustain across. A hand mute still wins.
        hammer_on_db is the typical relative level of a linked ascending
        stop at equal velocities. An explicit fret_level_db overrides it.
        Supply a scalar or six values from high E to low E, with None
        for any string that should retain the normal arrival model.
        hammer_response rows contain string, ascending interval, destination
        fret and H1–H5 offsets in dB. Only linked hammer-ons are affected.
        match_fret_level measures the same flanks as fit_fret_level when
        both notes are long enough. Applies to explicit dB targets only.
        hammer_levels rows (string, ascending interval, destination fret,
        relative dB) override hammer_on_db for calibrated positions only.
        """
        return cls.responsive(**{'body_model': 'concert', **overrides})

    @classmethod
    def responsive(cls, **overrides):
        """Steel guitar with prepared contact and velocity-dependent pitch relaxation."""
        controls = dict(attack='prepared', pluck_model='finite', pick_position=.1917,
                        tension=1., loss_amount=1., linked_stops=True)
        return cls(**{**controls, **overrides})

    def __post_init__(self):
        validate_sympathetic(self)
        _check('peak_softening', self.peak_softening, 0., 1.)
        _check('upper_beating', self.upper_beating, 0., 1.)
        _check('upper_touch', self.upper_touch, 0., 1.)
        _check('pick_spread', self.pick_spread, 0., 100.)
        _check('pull_off_damping', self.pull_off_damping, 0., 1.)
        _check('legato_gap', self.legato_gap, 0., .25)
        if type(self.match_fret_level) is not bool or (self.match_fret_level and not self.linked_stops):
            raise ValueError('match_fret_level must be boolean and requires linked_stops')
        if self.legato_gap != .025 and not self.linked_stops:
            raise ValueError('legato_gap requires linked_stops')
        if not isinstance(self.hammer_response, (tuple, list)):
            raise ValueError('hammer_response must be a sequence')
        hammer = {}
        for row in self.hammer_response:
            if not self.linked_stops or not isinstance(row, (tuple, list)) or len(row) != 8:
                raise ValueError('hammer_response needs linked stops and rows with five gains')
            wire, interval, fret, *levels = row
            key = wire, interval, fret
            if (any(type(x) is not int for x in key) or not 1 <= wire <= 6
                    or not 1 <= interval <= fret <= 20 or key in hammer):
                raise ValueError('hammer_response needs unique playable positions')
            hammer[key] = (*key, *(_check('hammer_response', x, -12., 12.) for x in levels))
        object.__setattr__(self, 'hammer_response', tuple(hammer.values()))
        if not isinstance(self.hammer_levels, (tuple, list)):
            raise ValueError('hammer_levels must be a sequence')
        targets = {}
        for row in self.hammer_levels:
            if not self.linked_stops or not isinstance(row, (tuple, list)) or len(row) != 4:
                raise ValueError('hammer_levels requires linked stops and rows of four numbers')
            wire, interval, fret, value = row
            key = wire, interval, fret
            if (any(type(x) is not int for x in key) or not 1 <= wire <= 6
                    or not 1 <= interval <= fret <= 20 or key in targets):
                raise ValueError('hammer_levels needs unique playable positions')
            targets[key] = (*key, _check('hammer_levels', value, -24., 6.))
        object.__setattr__(self, 'hammer_levels', tuple(targets.values()))
        if self.hammer_on_db is not None:
            if isinstance(self.hammer_on_db, (list, tuple)):
                if len(self.hammer_on_db) != 6:
                    raise ValueError('hammer_on_db needs six string levels')
                levels = tuple(None if x is None else _check('hammer_on_db', x, -24., 6.) for x in self.hammer_on_db)
                object.__setattr__(self, 'hammer_on_db', levels if any(x is not None for x in levels) else None)
            else:
                _check('hammer_on_db', self.hammer_on_db, -24., 6.)
            if not self.linked_stops:
                raise ValueError('hammer_on_db requires linked_stops')
        if self.pull_off_damping and not self.linked_stops:
            raise ValueError('pull_off_damping requires linked_stops')
        if not isinstance(self.fret_losses, (list, tuple)):
            raise ValueError('fret_losses must be a sequence')
        losses = {}
        for row in self.fret_losses:
            if not isinstance(row, (list, tuple)) or len(row) != 12:
                raise ValueError('fret_losses needs string, fret and ten rates')
            wire, fret, *rates = row
            if (type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int
                    or not 0 <= fret <= 20 or (wire, fret) in losses):
                raise ValueError('fret_losses needs distinct positions on strings 1..6 and frets 0..20')
            losses[wire, fret] = (wire, fret, *(_check('fret_losses', x, -6., 8.) for x in rates))
        if losses and self.body_model != 'concert':
            raise ValueError('fret_losses requires concert body')
        object.__setattr__(self, 'fret_losses', tuple(losses.values()))
        if not isinstance(self.fret_balance, (list, tuple)):
            raise ValueError('fret_balance must be a sequence')
        balances = {}
        for row in self.fret_balance:
            if not isinstance(row, (list, tuple)) or len(row) != 12:
                raise ValueError('fret_balance needs string, fret and ten offsets')
            wire, fret, *values = row
            if (type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int
                    or not 0 <= fret <= 20 or (wire, fret) in balances or self.body_model != 'concert'):
                raise ValueError('fret_balance requires distinct concert guitar positions')
            balances[wire, fret] = (wire, fret, *(_check('fret_balance', x, -12., 12.) for x in values))
        object.__setattr__(self, 'fret_balance', tuple(balances.values()))
        object.__setattr__(self, 'strum_softness', _check('strum_softness', self.strum_softness, 0., 1.))
        if not isinstance(self.open_stiffness, (list, tuple)) or len(self.open_stiffness) not in (0, 6):
            raise ValueError('open_stiffness requires six coefficients')
        object.__setattr__(self, 'open_stiffness',
                           tuple(_check('open_stiffness', b, 0., .001) for b in self.open_stiffness))
        object.__setattr__(self, 'stereo_width', _check('stereo_width', self.stereo_width, -3., 3.))
        object.__setattr__(self, 'pick_edge', _edge_controls(self.pick_edge, self.attack, self.body_model))
        amounts = self.body_coupling
        if not isinstance(amounts, (tuple, list)):
            amounts = (amounts,) * 3
        if len(amounts) != 3:
            raise ValueError('body_coupling needs one strength or three mode strengths')
        amounts = tuple(_check('body_coupling', x, 0., 1.) for x in amounts)
        object.__setattr__(self, 'body_coupling', amounts)
        if any(amounts) and self.body_model != 'concert':
            raise ValueError('body_coupling requires the concert body')
        if self.body_model not in ('standard', 'concert'):
            raise ValueError('body_model must be standard or concert')
        if not isinstance(self.linked_stops, bool):
            raise ValueError('linked_stops must be boolean')
        if self.linked_stops and not self.damp_replucks:
            raise ValueError('linked_stops requires damp_replucks')
        if self.pluck_model not in ('legacy', 'finite'):
            raise ValueError('pluck_model must be legacy or finite')
        object.__setattr__(self, 'tension', _check('tension', self.tension, 0., 2.))
        object.__setattr__(self, 'loss_amount', _check('loss_amount', self.loss_amount, 0., 1.))
        if self.attack not in ('legacy', 'prepared'):
            raise ValueError('attack must be legacy or prepared')
        if self.pick_lead is not None:
            if self.attack != 'prepared':
                raise ValueError('pick_lead requires a prepared attack')
            object.__setattr__(self, 'pick_lead', _check('pick_lead', self.pick_lead, 0., MAX_LEAD))
        if not isinstance(self.damp_replucks, bool):
            raise ValueError('damp_replucks must be boolean')
        for key, lo, hi in (('pick_position', .01, .5), ('pick_hardness', 0., 1.), ('contact', 0., 3.),
                            ('sustain', .1, 5.), ('polarization', 0., .8), ('release', .001, 3.),
                            ('level', 0., 4.)):
            object.__setattr__(self, key, _check(key, getattr(self, key), lo, hi))

    def to_spec(self):
        spec = super().to_spec()
        if not self.open_stiffness:
            spec.pop('open_stiffness')
        if not self.fret_losses:
            spec.pop('fret_losses')
        if not self.fret_balance:
            spec.pop('fret_balance')
        if not self.peak_softening:
            spec.pop('peak_softening')
        if not self.upper_beating:
            spec.pop('upper_beating')
        if not self.upper_touch:
            spec.pop('upper_touch')
        if not self.pick_spread:
            spec.pop('pick_spread')
        if not self.pull_off_damping:
            spec.pop('pull_off_damping')
        if self.legato_gap == .025:
            spec.pop('legato_gap')
        if self.hammer_on_db is None:
            spec.pop('hammer_on_db')
        if not self.hammer_response:
            spec.pop('hammer_response')
        if not self.match_fret_level:
            spec.pop('match_fret_level')
        if not self.hammer_levels:
            spec.pop('hammer_levels')
        if not self.strum_softness:
            spec.pop('strum_softness')
        if not self.stereo_width:
            spec.pop('stereo_width')
        if not any(self.pick_edge):
            spec.pop('pick_edge')
        if not any(self.body_coupling):
            spec.pop('body_coupling')
        if self.body_model == 'standard':
            spec.pop('body_model')
        if not self.linked_stops:
            spec.pop('linked_stops')
        if self.pluck_model == 'legacy':
            spec.pop('pluck_model')
        if not self.tension:
            spec.pop('tension')
        if not self.loss_amount:
            spec.pop('loss_amount')
        if not self.sympathetic:
            spec.pop('sympathetic')
        if self.attack == 'legacy':
            spec.pop('attack')
        if self.pick_lead is None:
            spec.pop('pick_lead')
        return spec

    def lead_time(self):
        return MAX_LEAD if self.attack == 'prepared' else 0.

    def release_time(self):
        return self.release

    def choke_group_for(self, pitch, params):
        return _string_group(params.get('string')) if self.damp_replucks else None

    def voice(self, v: Voice, ctx: RenderContext, rng: np.random.Generator) -> np.ndarray:
        return self.voice_with_lead(v, ctx, rng)[1]

    def voice_with_lead(self, v: Voice, ctx: RenderContext, rng: np.random.Generator):
        p = v.params
        lead = None
        length = self.pick_lead
        lead_db = None
        if 'pick_level_db' in p:
            if self.attack != 'prepared':
                raise ValueError('pick_level_db requires a prepared attack')
            lead_db = _check('pick_level_db', p['pick_level_db'], -60., -10.)
        if 'pick_lead' in p:
            if self.attack != 'prepared':
                raise ValueError('pick_lead requires a prepared attack')
            length = _check('pick_lead', p['pick_lead'], 0., MAX_LEAD)
        auto = next((6-j for j in range(5, -1, -1) if _STANDARD_TUNING[j] <= v.pitch), 6)
        string = p.get('string', auto)
        if type(string) is not int or not 1 <= string <= 6:
            raise ValueError('string must be an integer from 1 to 6')
        fret = np.clip(v.pitch-_STANDARD_TUNING[6-string], 0., 20.)
        pick = _check('pick_position', p.get('pick_position', self.pick_position), .01, .5)
        hardness = _check('pick_hardness', p.get('pick_hardness', self.pick_hardness), 0., 1.)
        spread = _check('pick_spread', p.get('pick_spread', self.pick_spread), 0., 100.)
        upper_touch = _check('upper_touch', p.get('upper_touch', self.upper_touch), 0., 1.)
        tension = _check('tension', p.get('tension', self.tension), 0., 2.)
        fast = None
        if 'attack_cents' in p:
            fast = _check('attack_cents', p['attack_cents'], 0., 12.)
            if not tension:
                raise ValueError('attack_cents requires positive tension')
        damping = _check('loss_amount', p.get('loss_amount', self.loss_amount), 0., 1.)
        legato = bool(p.get('legato', False))
        edge, friction = self.pick_edge
        if 'pick_edge' in p:
            edge, friction = _edge_controls(p['pick_edge'], self.attack, self.body_model)
        sr = ctx.sr
        gate = ctx.samples(v.dur)
        incoming = v.incoming if isinstance(v, LinkedPluck) else None
        outgoing = v.outgoing if isinstance(v, LinkedPluck) else None
        level_db = None
        if 'fret_level_db' in p:
            if not self.linked_stops or incoming is None or not legato:
                raise ValueError('fret_level_db requires an incoming linked note')
            level_db = _check('fret_level_db', p['fret_level_db'], -24., 6.)
        elif incoming is not None and v.pitch > incoming.previous_pitch:
            target = self.hammer_on_db[string-1] if isinstance(self.hammer_on_db, tuple) else self.hammer_on_db
            if self.hammer_levels:
                key = string, v.pitch-incoming.previous_pitch, v.pitch-_STANDARD_TUNING[6-string]
                target = next((row[3] for row in self.hammer_levels if row[:3] == key), target)
            if target is not None:
                relative = np.clip(v.vel/incoming.previous_velocity, .4, 1.8)
                level_db = np.clip(target+20.*np.log10(relative), -24., 6.)
        if outgoing is not None:
            gate = max(gate, outgoing.offset+outgoing.length)
        n = gate+ctx.samples(self.release)
        if not v.vel or not n:
            return None, np.zeros(n)
        t = np.arange(n)/sr
        curve = pitch_curve(p, n, sr, vibrato_shape='push', rng=rng)
        if tension and not legato:
            motion = tension*pitch_offset(t, string-1, v.vel, attack_cents=fast)
            curve = motion if curve is None else curve+motion
        if curve is not None:
            ratio = np.exp2(curve/12.)
            if not np.isfinite(ratio).all() or np.any(ratio <= 0):
                raise ValueError('invalid pitch curve')
            clock = (np.cumsum(ratio)-ratio)/sr
        h, freq, db, rate, lift = modes(string-1, fret, v.freq, v.vel, sr, open_stiffness=self.open_stiffness)
        # A finite-width stroke rounds the comb zeros. Small differences
        # of angle and mode coupling keep repeated plucks distinct.
        if self.pluck_model == 'finite':
            comb, pressure = finite_pluck(h, string-1, fret, pick, v.vel, rng.normal(0., .006))
            db += pressure
        else:
            point = np.clip(pick*2.**(fret/16.)+rng.normal(0., .006), .01, .88)
            comb = np.sin(np.pi*h*point)
            db += 10.*np.log10(.28+1.44*comb**2)
        db += (hardness-.5-.32*legato)*4.3*np.minimum(4., np.log2(h))
        db += rng.normal(0., 1.65, len(h))
        # The short release is brightest on hard strokes near the treble end.
        treble = np.clip((v.pitch-48.)/24., 0., 1.)
        hard = np.clip((v.vel-.63)/.27, 0., 1.)
        db += hard*np.minimum(1., freq/2600.)*(3.+treble)
        db -= np.minimum(1., freq/2800.)*np.clip((.63-v.vel)/.28, 0., 1.)*3.
        variation = rng.uniform(.85, 1.15, len(h))
        touch = np.interp(v.vel, [.35, .63, .90], [1.09, 1., .87])
        if damping:
            rate, lift = adjust_losses(h, string-1, fret, rate*touch, lift, damping)
            rate = rate*variation/self.sustain
        else:
            rate = rate*variation/self.sustain
            rate *= touch
        concert = self.body_model == 'concert'
        if concert:
            body, loss, burst, late = voicing(h, string-1, fret, v.freq, v.vel)
            db += body
            rate = np.maximum(2.6/self.sustain, rate+loss/self.sustain)
            # The late vibration can outlast the first, but never grow.
            late = np.clip(late/self.sustain, -6./self.sustain, rate-1.6/self.sustain)
            tail = np.maximum(0., t-.52)
            tail += .04*np.expm1(-tail/.04)
            front = np.exp(-t/.15)-np.exp(-.055/.15)
        position = v.pitch-_STANDARD_TUNING[6-string]
        losses = next((row[2:] for row in self.fret_losses if row[:2] == (string, position)), ())
        if losses:
            duration = np.clip(t-.14, 0., 1.19)/self.sustain
        gain = np.copysign(10.**(db/20.), comb)
        if self.fret_balance:
            offsets = next((row[2:] for row in self.fret_balance if row[:2] == (string, position)), ())
            _balance_modes(gain, offsets)
        if self.hammer_response and incoming is not None and legato:
            key = string, v.pitch-incoming.previous_pitch, position
            offsets = next((row[3:] for row in self.hammer_response if row[:3] == key), ())
            _balance_modes(gain, offsets)
        coupled = any(self.body_coupling) and v.freq < 310.
        soften = self.peak_softening*np.clip((v.pitch-55.)/10., 0., 1.)
        if soften:
            # Compare each mode to total power at the 55 ms anchor.
            # A soft knee limits ringing partials without gating quiet ones.
            total = 20.*np.log10(max(np.linalg.norm(gain), 1.e-12))
            ceiling = np.interp(freq, (1100., 1650., 2500., 3500., 7000.), (0., -10., -17., -22., -25.))
        if coupled:
            prompt_rate, slow_rate = body_losses(freq, self.body_coupling)
            prompt_clock, plate_clock = coupling_clocks(t, self.sustain)
        fast = np.exp(-t/.16)-np.exp(-.055/.16)
        scrape_db = 0.
        if (edge or friction) and not legato:
            boost, scrape = pick_edge(string, v.vel, freq)
            scrape_db = friction * scrape
            u = np.clip((t-.05)/.21, 0., 1.)
            early = edge * (1. - u*u*(3. - 2.*u))
        upper = upper_touch*np.clip((v.pitch-55.)/6., 0., 1.) if string <= 3 and not legato else 0.
        air_db = 0.
        if upper:
            # Measured Meta Steel strokes have a stronger pitched middle
            # and less friction on hard attacks. Do not lift ringing peaks
            # above the usual soft knee or change the long-term decay.
            soft = np.clip((.63-v.vel)/.28, 0., 1.)
            center = (3.4, 2.2, 1.7)[string-1] + hard*(-.2, -.6, 1.)[string-1]
            boost_db = upper*(1.-soft)*center*np.interp(freq, (1550., 2200., 3700., 4900.), (0., 1., 1., 0.))
            u = np.clip((t-.05)/.26, 0., 1.)
            body_attack = 1.-u*u*(3.-2.*u)
            scrape_db -= upper*hard*(4., 5., 5.)[string-1]
            air_db = -5.*upper if string == 1 else 0.
        y = np.zeros(n)
        beating = self.upper_beating*np.clip((v.pitch-55.)/6., 0., 1.) if string <= 3 else 0.
        for k, f in enumerate(freq):
            angle = rng.normal(0., .75)
            delta = 2.**(rng.uniform(-1.9, 1.9)/1200.)
            weight = self.polarization
            if beating and k < 6:
                # Couple a weaker secondary plane with a wider split.
                # Limit relative separation on the fundamental to avoid
                # pulling the perceived pitch of a stopped note.
                floor = 3.55 + 900.*abs(delta-1.)
                split = min(.006, np.hypot(delta-1., floor/f))
                delta += beating*np.copysign(split-abs(delta-1.), delta-1.)
                weight *= 1.-beating*(.79, .68, .54, .51, .49, .49)[k]
            cross = angle+rng.uniform(-np.pi, np.pi)
            sign = np.pi if gain[k] < 0 else 0.
            if incoming is not None and k < len(incoming.phases):
                primary, secondary, delta = incoming.phases[k]
                angle, cross = primary-sign, secondary-sign
            if outgoing is not None:
                # Retain phases of both vibration planes by partial order,
                # including pitch bends and the sign of the bridge readout.
                instant = t[outgoing.offset] if curve is None else clock[outgoing.offset]
                advanced = 2*np.pi*f*instant
                outgoing.phases.append(((angle+sign+advanced) % (2*np.pi),
                                        (cross+sign+advanced*delta) % (2*np.pi), delta))
            state = np.exp(1j*angle)
            other = weight*np.exp(1j*cross)
            w = 2*np.pi*f
            if curve is None:
                wave = _block_mode(n, sr, 0., w, state, 60./rate[k])
                if self.polarization:
                    wave += _block_mode(n, sr, 0., w*delta, other, 76./rate[k])
                wave *= min(1., (.47-f/sr)/.07)
            else:
                wave = np.cos(w*clock+angle)*np.exp(-np.log(10.)/20.*rate[k]*t)
                if self.polarization:
                    wave += weight*np.cos(w*delta*clock+cross)*np.exp(-np.log(1000.)/76.*rate[k]*t)
                wave *= np.clip((.47-f*ratio/sr)/.07, 0., 1.)
            envelope = .055*rate[k]+lift[k]*fast
            if edge and not legato and boost[k]:
                envelope += boost[k]*early
            if upper and boost_db[k]:
                envelope += boost_db[k]*body_attack
            if concert and k < 29:
                envelope += burst[k]*front+late[k]*tail
            if k < len(losses):
                # Even the slower polarization must dissipate energy.
                floor = 1. - self.sustain*(rate[k]*60./76. - max(0., late[k]))
                envelope -= max(losses[k], min(0., floor))*duration
            if coupled and f < 310.:
                envelope -= prompt_rate[k]*prompt_clock + slow_rate[k]*plate_clock
            if soften and k and f > 1100.:
                # Fade the threshold with the note so the tone does not
                # brighten suddenly after the attack. Preserve modal phase.
                excess = 20.*np.log10(max(abs(gain[k]), 1.e-12)) - total - ceiling[k]
                excess += envelope - rate[k]*t + np.minimum(8., t*12.)
                envelope -= .85*soften*np.clip(2.*np.logaddexp(0., excess*.5), 0., 12.)
            if spread and not legato and k:
                # Gaussian spread of release times, relative to the fundamental.
                # The separate contact noise and preparation retain their edge.
                wave *= np.exp(-.5*(2.*np.pi*spread*1.e-6)**2*(f*f-freq[0]**2))
            y += gain[k]*wave*np.exp(np.log(10.)/20.*envelope)
        if legato:
            if incoming is not None:
                unload = self.pull_off_damping if incoming.previous_pitch > v.pitch else 0.
                incoming.arrive(y, sr, v.vel, unloading=unload, level_db=level_db, gate=gate)
            else:
                y *= .65*(1.-np.exp(-t/.008))
        elif self.attack == 'prepared':
            y *= 1.-np.exp(-t/(.0024-.0011*v.vel))
            if self.contact:
                # The number of noise draws at release depends on gate
                # length. Give the earlier gesture its own random stream.
                hand = np.random.default_rng(rng.integers(0, 2**63))
                y += self.contact*release_contact(n, sr, v.vel, v.pitch, rng, scrape_db=scrape_db, air_db=air_db)
                sampled = preparation(v.vel, hand)
                tension = np.linalg.norm(gain)*self.contact*self.level
                lead = loading(sr, sampled if length is None else length, v.freq, tension, v.vel, string, hand)
        else:
            delay = .009*min(1., max(0., (v.vel-.35)/.28))*(1.-.47*hard)
            y *= 1.-np.exp(-np.maximum(t-delay, 0.)/.003)
            if self.contact:
                y += self.contact*_contact(n, sr, v.vel, v.pitch, rng)
        if outgoing is not None:
            descending = outgoing.next_pitch is not None and outgoing.next_pitch < v.pitch
            outgoing.depart(y, sr, unloading=self.pull_off_damping if descending else 0.,
                            match_level=self.match_fret_level)
        main = self.level*y*_gate(gate, n, sr, self.release)
        if 'strum_touch' in p and not legato:
            main = sweep_response(main, sr, p['strum_touch'], self.strum_softness)
        if lead is not None and lead_db is not None:
            rms = np.sqrt(np.mean(main[:ctx.samples(.1)]**2))
            lead *= rms*10.**(lead_db/20.)/max(1e-12, np.sqrt(np.mean(lead**2)))
        return lead, main
