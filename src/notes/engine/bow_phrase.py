"""Compile adjacent score events into one continuous bowed voice for DSP only."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import groupby

import numpy as np
from scipy.signal import butter, sosfiltfilt

from notes.engine.dsp import stable_seed
from notes.ir.dynamics import bow_turn_controls, finger_change_controls
from notes.ir.score import NoteEvent, TempoMap


def bow_treble(wave, sr, edge, air):
    """Split the mixed string and friction signal into complementary bands.

    The offline crossovers have zero phase, so the two residuals add back
    without a delay. Omit a band where its crossover is above Nyquist.
    """
    if len(wave) < 2 or sr <= 7000 or (edge is None and air is None):
        return wave

    def upper(hz):
        if hz >= sr/2:
            return 0.
        sos = butter(4, hz, btype="high", fs=sr, output="sos")
        return sosfiltfilt(sos, wave, padlen=min(15, len(wave)-1))

    high = upper(7000)
    result = wave.copy()
    if edge is not None:
        result += np.expm1(edge*(np.log(10.)/20.))*(upper(3500)-high)
    if air is not None:
        result += np.expm1(air*(np.log(10.)/20.))*high
    return result


def bow_sensitivity(name, value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not 0 <= value <= 1):
        raise ValueError(f'{name} must be finite and in [0,1]')
    return float(value)


def bow_levels(points, t, duration):
    """Linear in decibels, constant outside the knots and into the release."""
    if not duration or not points or not any(db for _, db in points):
        return None
    axis, levels = np.asarray(points).T
    return np.interp(t, duration*axis, levels)


def vibrato_profile(rows):
    """Relative time, peak-depth multiplier and rate multiplier per knot."""
    if not isinstance(rows, (tuple, list)) or len(rows) > 32:
        raise ValueError('vibrato_profile needs up to 32 rows')
    result = []
    for row in rows:
        if (not isinstance(row, (tuple, list)) or len(row) != 3
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                       for v in row)):
            raise ValueError('vibrato_profile needs numeric triples')
        time, depth, rate = row
        if (not 0 <= time <= 1 or not 0 <= depth <= 4 or not .1 <= rate <= 4
                or (result and time <= result[-1][0])):
            raise ValueError('vibrato_profile needs increasing fractions, depth 0..4 and rate .1..4')
        result.append(tuple(map(float, row)))
    return tuple(result)


def finger_phase(phase, amount, rng):
    """Smooth variation of cycle length around the integrated finger rate.

    The derivative lies within 7.1% of the requested rate. The phase
    deviation stays bounded even on long notes. Do not consume the draws
    used by the bow, which would also change the noise in comparisons.
    """
    source = np.random.default_rng(stable_seed('finger', rng.bit_generator.state))
    offsets = source.uniform(-np.pi, np.pi, 3)
    change = np.zeros_like(phase)
    for speed, depth, start in zip((.163, .287, .371), (.105, .09, .075), offsets, strict=True):
        change += depth * (np.sin(speed * phase + start) - np.sin(start))
    return phase + amount * change


def slow_excursion(t, rng, name):
    """Bounded, zero-centred motion on a fixed clock independent of note length."""
    if not len(t):
        return np.zeros_like(t)
    source = np.random.default_rng(stable_seed(name, rng.bit_generator.state))
    clock = np.arange(int(np.ceil(t[-1]*100))+2)/100.
    rates = source.uniform(.85, 2.25, 5)
    offsets = source.uniform(-np.pi, np.pi, 5)
    values = np.sin(2*np.pi*clock[:, None]*rates + offsets).sum(axis=1)*np.sqrt(.4)
    return np.interp(t, clock, np.clip(values, -2.4, 2.4))*np.minimum(t/.22, 1.)


def quiet_finger(t, rng, smoothing=0.):
    """Smooth small fluctuations on sustained notes without deliberate vibrato."""
    source = np.random.default_rng(stable_seed('quiet-finger', rng.bit_generator.state))
    clock = np.arange(int(np.ceil(t[-1]*500))+2)/500.
    # Keep both slow intonation movement and a weaker fast component.
    rates = np.r_[source.uniform(.8, 3.2, 6), source.uniform(9., 21., 6)]
    offsets = source.uniform(-np.pi, np.pi, len(rates))
    waves = np.sin(2*np.pi*clock[:, None]*rates + offsets)
    fast = .23 - .10*smoothing
    values = (.34*waves[:, :6].sum(axis=1) + fast*waves[:, 6:].sum(axis=1))/np.sqrt(3.)
    return np.interp(t, clock, np.clip(values, -1., 1.))*np.minimum(t/.1, 1.)


def bowed_vibrato(points, t, duration, depth, rate, delay, *, wander=0., drift=0., quiet=0., smoothing=0., rng=None):
    """Integrate instantaneous rate, holding endpoint controls into release."""
    if (not np.isfinite((depth, rate, delay)).all() or depth < 0 or rate <= 0 or delay < 0):
        raise ValueError('invalid profiled vibrato depth, rate or delay')
    if duration <= delay or depth == 0 or not len(t):
        return np.zeros_like(t)
    position = (t-delay)/(duration-delay)
    if points:
        knots, depths, rates = np.asarray(points).T
        amp = depth*np.interp(position, knots, depths)
        speed = rate*np.interp(position, knots, rates)
        # Integrate only the active part of the interval crossing a fractional delay.
        dt = np.diff(np.maximum(t-delay, 0.))
        phase = np.r_[0., np.cumsum(dt*(speed[1:]+speed[:-1])*np.pi)]
    else:
        amp = depth*np.clip((t-delay)/.3, 0., 1.)
        phase = 2.*np.pi*rate*np.maximum(t-delay, 0.)
    if wander:
        phase = finger_phase(phase, wander, rng)
    motion = amp*np.sin(phase)
    if quiet:
        irregular = quiet_finger(np.maximum(t-delay, 0.), rng, smoothing)
        periodic = 1.-(.86+.08*smoothing)*quiet
        motion = periodic*motion + quiet*np.minimum(amp, .085)*irregular
    if drift:
        # Follow finger depth, including delayed entry. Cap extreme profiles.
        amount = np.minimum(.2*amp, .035)*drift
        motion += amount*slow_excursion(np.maximum(t-delay, 0.), rng, 'finger-centre')
    return motion


def shift_envelope(t, points, amount, strings=None, depths=None):
    """Reduce excursion without resetting phase or compounding adjacent shifts."""
    envelope = np.ones_like(t, dtype=float)
    for i, (left, right) in enumerate(zip(points[:-1], points[1:], strict=True)):
        if left[1] == right[1] or (strings is not None and strings[i] != strings[i+1]):
            continue
        start, end = left[0], right[0]
        lo, hi = np.searchsorted(t, (start-.62, end+.72))
        segment = t[lo:hi]
        u = np.clip(np.maximum((start-segment)/.62, (segment-end)/.72), 0., 1.)
        # A finger coming off an open string does not need the full
        # preparation used when both endpoints are stopped.
        overlap = min(depths[i], depths[i+1]) if depths is not None else 1.
        loss = .50*amount*overlap*(1.-u*u*(3.-2.*u))
        envelope[lo:hi] = np.minimum(envelope[lo:hi], 1.-loss)
    return envelope


def bow_variation(rows):
    """Pitch anchors with multipliers of the stochastic partial motion in dB."""
    if not isinstance(rows, (list, tuple)) or len(rows) > 128:
        raise ValueError("bow_variation expects at most 128 rows")
    result = []
    for row in rows:
        if (not isinstance(row, (list, tuple)) or not 2 <= len(row) <= 25 or len(row) != len(rows[0])
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                       for v in row)
                or not 0 <= row[0] <= 127 or any(not 0 <= v <= 3 for v in row[1:])
                or (result and row[0] <= result[-1][0])):
            raise ValueError("bow_variation needs increasing pitches and 1..24 factors in [0,3]")
        result.append(tuple(map(float, row)))
    return tuple(result)


def variation_scale(rows, keys, count):
    """Interpolate along a slur. Fade to unity within four semitones of the measured range."""
    table = np.asarray(rows).T
    axis = table[0]
    distance = np.maximum(axis[0]-keys, keys-axis[-1])
    fade = np.clip(1.-distance/4., 0., 1.)
    return np.stack([1.+fade*(np.interp(keys, axis, row)-1.) for row in table[1:count+1]], axis=1)


def variation_layers(layers):
    """Canonical (velocity, pitch table) pairs with shared harmonic width."""
    if not isinstance(layers, (tuple, list)) or len(layers) > 16:
        raise ValueError('bow_variation_layers expects at most 16 layers')
    result = []
    for pair in layers:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError('bow_variation_layers expects velocity and pitch table pairs')
        touch, rows = pair
        if (isinstance(touch, (bool, np.bool_)) or not isinstance(touch, (int, float, np.integer, np.floating))
                or not 0 <= touch <= 1 or (result and touch <= result[-1][0])):
            raise ValueError('bow_variation_layers needs increasing velocities in [0,1]')
        table = bow_variation(rows)
        if not table or (result and len(table[0]) != len(result[0][1][0])):
            raise ValueError('bow_variation_layers needs nonempty tables of equal width')
        result.append((float(touch), table))
    return tuple(result)


def layered_variation(layers, keys, touch, count):
    """Evaluate just the layers bracketing each point of the bow."""
    axis = np.array([v for v, _ in layers])
    index = np.interp(touch, axis, np.arange(len(axis)))
    width = min(count, len(layers[0][1][0])-1)
    out = np.zeros((len(keys), width))
    for i, (_, rows) in enumerate(layers):
        weight = 1.-abs(index-i)
        active = weight > 0.
        if active.any():
            out[active] += weight[active, None]*variation_scale(rows, keys[active], count)
    return out


def bow_fluctuations(t, count, amount, rng):
    """Residual partial levels in the 3–9 Hz band after pitch-linked colour.

    Use a fixed control clock independent of note length. Shared motion
    couples nearby partials without imposing one tremolo on the whole bow.
    """
    source = np.random.default_rng(stable_seed('bow-fluctuation', rng.bit_generator.state))
    clock = np.arange(int(np.ceil(t[-1]*125))+2) / 125.
    # One shared excursion per group plus an independent component.
    def excursions():
        rates = source.uniform(3.5, 8.5, 8)
        phases = source.uniform(-np.pi, np.pi, 8)
        return .5*np.sin(2*np.pi*clock[:, None]*rates + phases).sum(axis=1)

    gains = []
    fade = np.minimum(clock/.16, 1.) * amount
    for k in range(1, count+1):
        if (k-1) % 4 == 0:
            shared = excursions()
        spread = np.interp(k, (1, 2, 4, 7, 12, 24), (.48, .85, 1.24, 1.72, 1.96, 1.35))
        db = fade * spread * (.4*shared + np.sqrt(.84)*excursions())
        gains.append(np.exp2(np.clip(db, -5., 5.)/6.0206))
    return clock, gains


def colour_control(value):
    if not isinstance(value, (tuple, list)):
        return bow_sensitivity("vibrato_colour", value)
    if not 1 <= len(value) <= 27 or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
        or not -4. <= v <= 4. for v in value
    ):
        raise ValueError("vibrato_colour needs 1..27 partial slopes in [-4,4] dB per 10 cents")
    return tuple(map(float, value)) if any(value) else 0.


def vibrato_colour(centre, motion, order, amount):
    """Local radiation slope sampled by a vibrating finger.

    Two smooth log-frequency ripples give nearby frequencies related
    slopes without copying a particular instrument's measured modes.
    Bound the excursion on wide vibrato and use unity at the centre.
    """
    if isinstance(amount, tuple):
        # A supplied slope is the local derivative at the centre.
        return 10.**((amount[order-1] * 1.15 / 20.) * np.tanh(motion/.115))
    x = np.log2(centre * order / 440.)
    slope = .68*np.sin(2*np.pi*12.7*x+.51) + .32*np.sin(2*np.pi*19.3*x+1.17)
    span = np.interp(order, (1., 2., 4., 8., 16., 28.), (2., 3., 4.5, 5.8, 4., 0.))
    return 10.**((amount * span / 20.) * slope * np.tanh(motion/.115))


def bow_response(rows):
    """Canonicalize sparse (MIDI key, touch, H1 dB, ..., Hn dB) rows."""
    if not isinstance(rows, (tuple, list)) or len(rows) > 512:
        raise ValueError('bow_response needs up to 512 rows')
    if not rows:
        return ()
    result = []
    for row in rows:
        if (not isinstance(row, (tuple, list)) or not 3 <= len(row) <= 82 or len(row) != len(rows[0])
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                       for v in row)):
            raise ValueError('bow_response requires a rectangular table of numbers')
        if not (0 <= row[0] <= 127 and 0 <= row[1] <= 1 and all(-24 <= g <= 24 for g in row[2:])):
            raise ValueError('bow_response needs key 0..127, velocity 0..1 and gains in [-24,24] dB')
        result.append(tuple(map(float, row)))
    if len({r[:2] for r in result}) != len(result):
        raise ValueError('duplicate bow_response key and velocity')
    return tuple(sorted(result))


def string_responses(value, names, resolve):
    """Canonical per-string tables, also accepting JSON key/value pairs."""
    entries = value.items() if isinstance(value, dict) else value
    if not isinstance(value, (tuple, list, dict)):
        raise ValueError("string_responses requires pairs of strings and tables")
    tables = {}
    for pair in entries:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("string_responses requires pairs of strings and tables")
        name, rows = pair
        if name not in names or name in tables or not rows:
            raise ValueError(f"string_responses requires unique names in {names} with nonempty tables")
        tables[name] = bow_response(rows)
        for pitch, *_ in tables[name]:
            resolve(name, pitch)
    return tuple(sorted(tables.items()))


def string_response_path(voice, names, tables, fallback, t, pitches, velocities):
    """Blend in dB over the written transition, never switching on vibrato."""
    selected = [tables.get(name, fallback) for name in names]
    if all(rows == selected[0] for rows in selected):
        return response_gains(selected[0], pitches, velocities) if selected[0] else np.empty((len(t), 0))
    knots = np.array([p[0] for p in voice.params["bow_points"]])
    right = np.clip(np.searchsorted(knots, t), 1, len(knots)-1)
    u = np.clip((t-knots[right-1])/(knots[right]-knots[right-1]), 0., 1.)
    weight = u*u*(3.-2.*u)
    width = max(len(rows[0])-2 for rows in selected if rows)
    db = np.zeros((len(t), width))
    for name in dict.fromkeys(names):
        rows = tables.get(name, fallback)
        if not rows:
            continue
        use = np.array([n == name for n in names])
        mix = (1.-weight)*use[right-1] + weight*use[right]
        active = mix > 0.
        if np.any(active):
            gain = response_gains(rows, pitches[active], velocities[active])
            db[active, :gain.shape[1]] += mix[active, None]*np.log(gain)
    return np.exp(db)


def response_gains(rows, pitches, velocities):
    """Interpolate along each key's touch axis, then across pitch, fading at the edges."""
    table = {p: np.asarray(list(group)) for p, group in groupby(rows, key=lambda row: row[0])}
    keys = np.asarray(list(table), dtype=float)
    right = np.clip(np.searchsorted(keys, pitches), 0, len(keys)-1)
    left = np.maximum(0, right-1)
    gap = keys[right]-keys[left]
    frac = np.clip(np.divide(pitches-keys[left], gap, out=np.zeros_like(gap), where=gap > 0), 0., 1.)
    db = np.zeros((len(pitches), len(rows[0])-2))
    for indices, weights in ((left, 1.-frac), (right, frac)):
        for i in np.unique(indices):
            use = indices == i
            data = table[keys[i]]
            for h in range(db.shape[1]):
                db[use, h] += weights[use]*np.interp(velocities[use], data[:, 1], data[:, h+2])
    outside = np.maximum(0., np.maximum(keys[0]-pitches, pitches-keys[-1]))
    return 10**(db*np.maximum(0., 1.-outside[:, None]/4.)/20.)


def bow_phrases(events: Sequence[NoteEvent], tempo: TempoMap, *, fingerings: bool = False,
                cello_fingerings: bool = False) -> list[NoteEvent]:
    """Keep independent voices separate, break at rests and reject ambiguous overlaps."""
    string_key = 'cello_string' if cello_fingerings else 'violin_string'
    groups: dict[str, list[int]] = {}
    for i, e in enumerate(events):
        group = e.param('bow_group')
        if e.param('finger_change') is not None:
            finger_change_controls(e.param('finger_change'))
        if e.param('bow_turn') is not None:
            bow_turn_controls(e.param('bow_turn'))
        if group is not None:
            if not isinstance(group, str) or not group:
                raise ValueError('bow_group must be a nonempty string')
            groups.setdefault(group, []).append(i)
    result: dict[int, NoteEvent] = dict(enumerate(events))
    for indices in groups.values():
        indices.sort(key=lambda i: events[i].time)
        first = indices[0]
        points = []
        dips = []
        turns = []
        strings = []
        for pos, j in enumerate(indices[1:], start=1):
            i = indices[pos-1]
            prev, note = events[i], events[j]
            if prev.end > note.time:
                raise ValueError('overlapping notes on one bow, use separate bow groups')
            if prev.end < note.time:
                first, points, dips, turns = j, [], [], []
                strings = []
                continue
            start = events[first]
            params = dict(start.params)
            other = dict(note.params)
            params.pop('bow_turn', None)
            turn = other.pop('bow_turn', None)
            params.pop('finger_change', None)
            change = other.pop('finger_change', None)
            if fingerings or cello_fingerings:
                # Mirror the paired time knots below. An omitted assignment
                # inherits the instrument default, not the previous fingering.
                strings.extend((prev.param(string_key), note.param(string_key)))
                params.pop(string_key, None)
                other.pop(string_key, None)
            if other != params and {'bow_transition': .045, **other} != {'bow_transition': .045, **params}:
                raise ValueError('continuous bow requires common note parameters, use velocity for dynamics')
            if any(name in params for name in ('pitch_points', 'bend', 'slide', 'bow_points')):
                raise ValueError('continuous bow already defines its own pitch path')
            width = params.get('bow_transition', .045)
            depth, duration = params.get('bow_dip_db', 0.), params.get('bow_dip_time', .14)
            if change is not None:
                width, depth, duration = finger_change_controls(change)
            if isinstance(width, bool) or not isinstance(width, (float, int)) or not 0 < width <= 1.:
                raise ValueError('bow_transition must be in (0, 1] seconds')
            boundary = tempo.seconds(note.time)
            room = .4*min(boundary-tempo.seconds(prev.time), tempo.seconds(note.end)-boundary)
            half = min(width/2, room)
            local = boundary-tempo.seconds(start.time)
            if turn is not None:
                brake, recovery, level, pause = bow_turn_controls(turn)
                pause = min(pause, 1.5*room)
                brake = min(brake, .45*(boundary-tempo.seconds(prev.time))-pause/2.)
                recovery = min(recovery, .45*(tempo.seconds(note.end)-boundary)-pause/2.)
                turns.append((local, brake, recovery, level, pause))
                half = min(half, .005, brake, recovery)
            if (any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (depth, duration))
                    or not 0 <= depth <= 24 or not 0 < duration <= .5):
                raise ValueError('invalid bow dip depth or duration')
            if turn is None and depth and note.pitch != prev.pitch:
                dips.append((local, min(duration/2, room), depth))
            points.extend(((local-half, prev.pitch-start.pitch, prev.vel),
                           (local+half, note.pitch-start.pitch, note.vel)))
            del result[j]
            # Only materialize the complete path once per connected phrase.
            if pos+1 == len(indices) or events[indices[pos+1]].time != note.end:
                params['bow_points'] = tuple(points)
                if strings and (fingerings or any(s is not None for s in strings)):
                    params[f'_{string_key}s'] = tuple(strings)
                if turns:
                    params['_bow_turns'] = tuple(turns)
                if dips:
                    params['_bow_dips'] = tuple(dips)
                result[first] = replace(start, dur=note.end-start.time, params=tuple(sorted(params.items())))
    return list(result.values())


def soften_changes(wave, sr, dips):
    """Apply a raised cosine attenuation in dB around finger changes in place."""
    for center, half, depth in dips:
        if not (np.isfinite(center) and center >= 0 and 0 < half <= .25 and 0 <= depth <= 24):
            raise ValueError('invalid bow dip')
        lo = max(0, int(np.ceil((center-half)*sr)))
        hi = min(len(wave), int(np.ceil((center+half)*sr)))
        phase = np.pi*(np.arange(lo, hi)/sr-center)/half
        wave[lo:hi] *= 10**(-depth*(1+np.cos(phase))/40.)


def bow_curves(points, t):
    """Smooth pitch offsets and touch at the same boundaries, with flat endpoints."""
    path = np.asarray(points, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all()
            or path[0, 0] < 0 or np.any(np.diff(path[:, 0]) <= 0)
            or np.any((path[:, 2] < 0) | (path[:, 2] > 1))):
        raise ValueError('bow_points require increasing seconds, semitone offset and velocity in [0,1]')
    i = np.clip(np.searchsorted(path[:, 0], t), 1, len(path)-1)
    u = np.clip((t-path[i-1, 0])/(path[i, 0]-path[i-1, 0]), 0., 1.)
    w = u*u*(3.-2.*u)
    return tuple((1.-w)*path[i-1, col]+w*path[i, col] for col in (1, 2))
