"""Playable rock guitar strips. The complete performance is baked into the IR."""
from dataclasses import dataclass, replace
from math import isfinite, log10
from random import Random

from notes.engine import Cabinet, Delay, Fader, Filter, Room, SingleCoilGuitar, TwoStageDrive
from notes.engine.dsp import stable_seed
from notes.engine.finger import FingerHand, FingerStyle
from notes.engine.instruments.strings import _STANDARD_TUNING
from notes.lang.guitar import guitar_legato
from notes.lang.song import Track

_ROLES = {"lead": (14., .035), "harmony": (6.2, .41), "left": (-3.4, -.8), "right": (-3., .8)}


@dataclass(frozen=True)
class FretDynamics:
    """Arrival dB at fret nine for strings 1–6, then slopes per six frets and semitone."""

    hammer: tuple[float, ...]
    pull: tuple[float, ...]

    def __post_init__(self):
        for key in ('hammer', 'pull'):
            row = getattr(self, key)
            if (not isinstance(row, (tuple, list)) or len(row) != 8
                    or any(type(x) not in (int, float) or not isfinite(x) for x in row)):
                raise ValueError('expected eight finite coefficients per direction')
            object.__setattr__(self, key, tuple(map(float, row)))

    def level(self, string, previous, current):
        if type(string) is not int or not 1 <= string <= 6 or not isfinite(previous) or not isfinite(current):
            raise ValueError('expected string 1..6 and finite pitches')
        start = _STANDARD_TUNING[6-string]
        if min(previous, current) < start or previous == current:
            raise ValueError('expected a playable change of fret')
        row = self.hammer if current > previous else self.pull
        fret = min(20., current-start)
        steps = min(3., abs(current-previous))
        value = row[string-1]+row[6]*(fret-9.)/6.+row[7]*(steps-2.)
        return max(-8., min(2. if current > previous else 0., value))

    def apply(self, events, *, overwrite=False, max_drop_db=7.):
        """Set targets on a single fingered lead, keeping explicit levels by default.

        Bound accumulated transfer loss relative to the last pick. Written
        velocity changes remain independent of that budget. Hand-written
        targets reset the budget and become the new reference.
        """
        return self._apply(events, overwrite=overwrite, max_drop_db=max_drop_db)

    def _apply(self, events, *, overwrite=False, max_drop_db=7., skip_links=()):
        if (type(overwrite) is not bool or type(max_drop_db) not in (int, float)
                or not 0 <= max_drop_db <= 24):
            raise ValueError("invalid overwrite or max_drop_db")
        result = []
        transfer = 0.
        for i, note in enumerate(events):
            if not note.pitched or (result and (note.track != result[-1].track or note.time <= result[-1].time)):
                raise ValueError("expected an ordered, monophonic guitar line")
            if note.param("legato"):
                string = note.param("string")
                if not result or string != result[-1].param("string") or not note.vel or not result[-1].vel:
                    raise ValueError("expected a linked note on the previous string")
                if i in skip_links:
                    transfer = 0.
                elif overwrite or note.param("fret_level_db") is None:
                    prev = result[-1]
                    level = self.level(string, prev.pitch, note.pitch)
                    step = max(-max_drop_db-transfer, min(2.-transfer, level))
                    transfer += step
                    accent = max(-6., min(6., 20.*log10(note.vel/prev.vel)))
                    params = dict(note.params, fret_level_db=max(-24., min(6., step+accent)))
                    note = replace(note, params=tuple(sorted(params.items())))
                else:
                    transfer = 0.
            else:
                transfer = 0.
            result.append(note)
        return tuple(result)


def _rhythm(events, right):
    previous = None
    wire = 6
    used = set()
    for note in events:
        if previous is None or float(note.time-previous.time) > .08:
            wire = 6 if note.pitch < 45 else 5
            used.clear()
        else:
            wire -= 1
        possible = [s for s in range(1, 7) if s not in used and 0 <= note.pitch-_STANDARD_TUNING[6-s] <= 20]
        if not possible:
            raise ValueError("unplayable rhythm chord")
        wire = note.param("string", min(possible, key=lambda s: abs(s-wire)))
        if type(wire) is not int or wire not in possible:
            raise ValueError("invalid or duplicate string in rhythm chord")
        used.add(wire)
        params = dict(note.params, string=wire)
        params.setdefault("pick_hardness", .46 if right else .39)
        yield replace(note, params=tuple(sorted(params.items())))
        previous = note


def finger_vibrato(duration, *, wire=1, seed=0, slow=False, strength=1.):
    """Plan successive upward pushes for a held note, releasing before its end.

    The timing and depth ranges are based on EG-IPT single notes on the
    three plain strings. Short notes use one shallow gesture or none.
    """
    if (type(duration) not in (int, float) or not 0 < duration <= 20 or type(wire) is not int
            or not 1 <= wire <= 6 or type(slow) is not bool or type(strength) not in (int, float)
            or not 0 <= strength <= 2):
        raise ValueError("invalid finger vibrato controls")
    if not strength or duration < (.8 if slow else .35):
        return ()
    rng = Random(seed)
    span = min(1., duration/1.1)
    start = min(.46 if slow else .30, duration*.36)*rng.uniform(.90, 1.10)
    period = (.94 if slow else .207)*rng.uniform(.93, 1.07)
    depth = (.74 if slow else (.53, .56, .65)[min(wire, 3)-1])*strength*span
    pulses = []
    while start < duration:
        width = min(duration-start, period*rng.uniform(.85, 1.))
        if width < .56*period:
            break
        crest = start+width*rng.uniform(.40, .58)
        amount = depth*rng.uniform(.79, 1.19)*min(1., width/(.85*period))
        pulses.append((start, crest, start+width, amount))
        start += width+period*rng.uniform(.01, .10)
        period = max(.7 if slow else .16, min(1.1 if slow else .25, period*rng.uniform(.9, 1.07)))
    return tuple(pulses)


def _trill_links(events, tempo):
    """Keep rapid alternations on one playable plain string, without intermediate picks."""
    links = set()
    start = 0
    while start+3 < len(events):
        first = events[start]
        wires = {1, 2, 3}
        end = start
        while end < len(events):
            note = events[end]
            if (not note.pitched or note.param("palm_mute") or note.param("damp_strings")
                    or tempo.seconds(note.end)-tempo.seconds(note.time) < .007):
                break
            if end > start:
                prev = events[end-1]
                if (note.param("pick_again") or not prev.param("hold", True)
                        or tempo.seconds(note.time)-tempo.seconds(prev.end) > .025+1.e-10
                        or not 0 < abs(note.pitch-prev.pitch) <= 2):
                    break
                if end > start+1 and (note.pitch != events[end-2].pitch
                                      or tempo.seconds(note.time)-tempo.seconds(prev.time) > .25+1.e-10):
                    break
            options = {w for w in wires if note.param("string") in (None, w)
                       and 0 <= note.pitch-_STANDARD_TUNING[6-w] <= 20}
            if not options:
                break
            wires = options
            end += 1
        if end-start < 4:
            start += 1
            continue
        wire = min(sorted(wires), key=lambda w: abs(first.pitch-_STANDARD_TUNING[6-w]-9))
        for i in range(start, end):
            note = events[i]
            events[i] = replace(note, params=tuple(sorted(dict(note.params, string=wire).items())))
        links.update(range(start+1, end))
        start = end
    return links


def _lead(events, tempo, ballad, reset, finger, fret_levels, trills):
    line = guitar_legato(events, tempo, gap=.28 if ballad else .15, reach=5, group_size=4)
    for i, note in enumerate(line):
        params = dict(note.params)
        if i in trills:
            params["legato"] = True
        duration = tempo.seconds(note.end)-tempo.seconds(note.time)
        if params["legato"] and (duration < .007 or tempo.seconds(note.time)-tempo.seconds(line[i-1].time) < .007):
            params["legato"] = False
        if params["legato"]:
            params.pop("slide", None)
            params.pop("slide_time", None)
            if fret_levels is None and i not in trills:
                params.setdefault("fret_level_db", .9 if note.pitch > line[i-1].pitch else -.45)
        elif reset and params.get("slide"):
            params["slide"] *= .64
            params["slide_time"] = min(duration*.24, .105)
        depths = (.14, .068, .012) if ballad else (.175, .107, .04)
        touch = dict(pick_hardness=.43, vibrato=depths[0 if duration > .65 else 1 if duration > .34 else 2],
                     vibrato_rate=4.75+.13*(i % 6), vibrato_delay=min(.26, .46*duration) if ballad else
                     min(.20, .24*duration))
        if not ballad and duration > .65:
            touch["expression_points"] = ((0., 1.), (.16, 1.), (.58*duration, .79), (duration, .46))
        if finger and (reset or "vibrato" not in params) and "vibrato_pulses" not in params:
            seed = stable_seed(note.track, str(note.time), note.pitch)
            if isinstance(finger, FingerHand):
                pulses = finger.pulses(min(duration, 20.), wire=params["string"], seed=seed)
            elif isinstance(finger, FingerStyle):
                pulses = finger.pulses(min(duration, 20.), seed=seed)
            else:
                pulses = finger_vibrato(min(duration, 20.), wire=params["string"], seed=seed, strength=finger)
            if pulses:
                params["vibrato_pulses"] = pulses
            else:
                touch["vibrato"] = 0.
        for key, value in touch.items():
            if reset or key not in params:
                params[key] = value
        yield replace(note, params=tuple(sorted(params.items())))


@dataclass(frozen=True, kw_only=True)
class _RockTrack(Track):
    role: str
    ballad: bool
    finger: float | FingerStyle | FingerHand
    fret_levels: FretDynamics | None

    def phrase(self, events, tempo, *, reset=False):
        if self.role in ("left", "right"):
            return tuple(_rhythm(events, self.role == "right"))
        events = list(events)
        trills = _trill_links(events, tempo) if self.instrument.trill_response else set()
        line = tuple(_lead(events, tempo, self.ballad, reset, self.finger, self.fret_levels, trills))
        if not self.fret_levels:
            return line
        if not trills:
            return self.fret_levels.apply(line)
        return self.fret_levels._apply(line, skip_links=trills)


def rock_guitar(name, role="lead", *, style="rock", pan=None, output_db=0., finger=0., dynamics=0., tight=False,
                fret_levels=None, rhythm_body=0., drive_trim_db=0., trill_response=0., pick_decay=0.,
                pick_rounding=0., partial_beats=0., tail_dynamics=0.):
    """Make a lead, harmony, left or right guitar track for Song.

    The rock style lets long notes decay. The ballad style sustains them.
    Use output_db to ride volume without altering pedal drive. Melody
    tracks expect one voice. Mark accents with pick_again=True and rests
    with hold=False on the preceding note. Rhythm tracks accept ascending
    power chords and palm_mute. Give double tracks distinct names.
    finger (0..2) enables individual vibrato pushes on longer lead
    notes. Pass a FingerStyle for measured timing and excursion instead.
    Explicit vibrato on a note takes precedence.
    dynamics (0..1) restores string accents and decay after clipping.
    fret_levels accepts FretDynamics for lead or harmony. Explicit
    fret_level_db on an individual note always takes priority.
    trill_response (0..1) keeps fast upper-string trills of four or more
    notes connected. The instrument controls transfer loss on these links
    instead of the automatic fret levels. Explicit note targets still win.
    tight=True routes rhythm guitars through one bass-compensated
    amp per take before panning, keeping drive independent of stereo position.
    rhythm_body (0..1) fills the midrange and rolls off the pickup top
    before the rhythm drive. It can be used with or without tight.
    pick_decay (0..1) lets ringing rhythm chords fall away faster after each stroke.
    pick_rounding (0..1) reduces the initial upper partials of each picked string.
    partial_beats (0..1) varies H3/H4 polarization beating by string and fret.
    tail_dynamics (0..1) restores local decay at the output of the pedal.
    drive_trim_db (-24..0) backs off the input of the distortion stage.
    Use output_db independently to level the resulting track in the mix.
    """
    if not isinstance(role, str) or role not in _ROLES or style not in ("rock", "ballad"):
        raise ValueError("expected lead/harmony/left/right and rock/ballad")
    if isinstance(output_db, bool) or not isinstance(output_db, (int, float)) or not -120 <= output_db <= 24:
        raise ValueError("output_db must be in [-120,24]")
    lead = role in ("lead", "harmony")
    if trill_response and not lead:
        raise ValueError("trill_response requires a melodic role")
    if type(drive_trim_db) not in (float, int) or not -24. <= drive_trim_db <= 0.:
        raise ValueError("drive_trim_db must be in [-24,0]")
    if lead and rhythm_body:
        raise ValueError("rhythm_body requires a rhythm role")
    if lead and pick_decay:
        raise ValueError("pick_decay requires a rhythm role")
    if lead and pick_rounding:
        raise ValueError("pick_rounding requires a rhythm role")
    if fret_levels is not None and (not lead or not isinstance(fret_levels, FretDynamics)):
        raise ValueError('fret_levels requires FretDynamics and a melodic role')
    if type(tight) is not bool or (tight and lead):
        raise ValueError("tight requires a boolean and a rhythm role")
    if ((not isinstance(finger, (FingerStyle, FingerHand))
         and (type(finger) not in (float, int) or not 0 <= finger <= 2))
            or (finger and not lead)):
        raise ValueError("finger requires a melodic role and strength in [0,2]")
    ballad, right = style == "ballad", role == "right"
    gain, default_pan = _ROLES[role]
    guitar = SingleCoilGuitar.dual_pick(
        rhythm_body=rhythm_body,
        pick_decay=pick_decay,
        pick_rounding=pick_rounding,
        partial_beats=partial_beats,
        trill_response=trill_response,
        match_fret_level=fret_levels is not None,
        amplified=False, linked_stops=True, fret_response=1., pick_softness=1.,
        pick_focus=1., length_loss=1., wire_dispersion=1., wound_loss=1., b_string_loss=1.,
        upper_balance=.38 if lead else 0., pick_return=.26, pull_off_level=.2 if lead else 0.,
        pick_position=.17 if right else None, sustain=(1.36 if ballad else 1.05) if lead else 1.,
        pick_noise=.21 if lead else .24)
    if lead:
        trim = -24.9 if role == "harmony" else -24.25 if ballad else -23.75
        fx = (TwoStageDrive.rodent(input_db=-25.5 if ballad else -28.5, trim_db=trim, dynamics=dynamics,
                                   tail_dynamics=tail_dynamics),
              Cabinet(model="stack_mic", tone=.16, room=0.),
              Filter(cutoff=3850.), Filter(kind="peak", cutoff=2300., gain_db=-6., q=.92),
              Filter(kind="highpass", cutoff=124.),
              Delay(time=.75, feedback=.20, mix=.135, tone=2350.), Room(decay=1.45, mix=.122))
    else:
        fx = (TwoStageDrive.rodent(input_db=-19.5 if right else -18.5, trim_db=-23.75, dynamics=dynamics,
                                   tail_dynamics=tail_dynamics),
              Cabinet(model="stack_mic", tone=.34 if right else .31, room=0.),
              Filter(kind="highpass", cutoff=118.), Filter(cutoff=3390.),
              Filter(kind="peak", cutoff=225., gain_db=-5., q=.74),
              Filter(kind="peak", cutoff=2230., gain_db=-5., q=.86), Room(decay=.72, mix=.067))
        if tight:
            # Move the gain reference with the amp. The shelves straddle
            # the clipper, with 8 dB less bass drive and 8 dB more treble.
            stage = replace(fx[0], input_db=fx[0].input_db+gain+8., trim_db=fx[0].trim_db-gain-7.5,
                            low_relief=1.)
            guitar = replace(guitar, amplified=True, drive_stage=stage, cabinet=fx[1].model, tone=fx[1].tone)
            fx = (fx[2], Filter(cutoff=2550.), *fx[4:])
    if drive_trim_db:
        if tight:
            stage = guitar.drive_stage
            guitar = replace(guitar, drive_stage=replace(stage, input_db=stage.input_db+drive_trim_db))
        else:
            fx = (replace(fx[0], input_db=fx[0].input_db+drive_trim_db), *fx[1:])
    if output_db:
        fx += (Fader(points=((0, output_db),)),)
    return _RockTrack(name, guitar, fx, gain, default_pan if pan is None else pan,
                      role=role, ballad=ballad, finger=finger, fret_levels=fret_levels)


def revoice_rock_guitars(score, roles, *, style="rock", reset_touch=False, finger=0., track_options=None):
    """Replace named guitar strips and plan their notes, preserving the original pans.

    Use reset_touch=True to replace older vibrato and expression settings.
    New chains replace the selected tracks' inserts, including ambience.
    track_options maps selected names to rock_guitar keyword arguments.
    Track settings override the global style and finger defaults. Names,
    roles and pan remain controlled by the score and roles mapping.
    """
    tracks = []
    events = score.events
    options = {} if track_options is None else track_options
    if not isinstance(options, dict) or options.keys() - roles.keys():
        raise ValueError("track_options must be keyed by selected guitar names")
    for name in roles:
        score.track(name)
    for track in score.tracks:
        if track.name not in roles:
            tracks.append(track)
            continue
        if track.instrument["type"] not in ("electric_guitar", "single_coil_guitar"):
            raise ValueError("expected an electric guitar track")
        role = roles[track.name]
        local = options.get(track.name, {})
        if not isinstance(local, dict) or local.keys() & {"name", "role", "pan"}:
            raise ValueError("track_options cannot change name, role or pan")
        settings = dict(style=style, finger=finger if role in ("lead", "harmony") else 0.)
        strip = rock_guitar(track.name, role, pan=track.pan, **(settings | local))
        tracks.append(strip.spec())
        events = strip.phrase_events(events, score.tempo_map(), reset=reset_touch)
    return replace(score, tracks=tuple(tracks), events=events)
