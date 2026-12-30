"""Fingering, radiation and friction for Violin.concert()."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import firwin2, lfilter, oaconvolve

from notes.engine import violin_response as vr
from notes.engine.dsp import biquad, stable_seed

NAMES = ("G", "D", "A", "E")
OPEN = np.array([55.0, 62.0, 69.0, 76.0])
HARMONICS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 22, 32, 48)
ORDER = (1, 2, 3, 5, 8, 14, 24, 48)
REGISTER = (55, 61, 65, 69, 76, 82, 88, 96, 105)
DYNAMICS = (0.35, 0.50, 0.65, 0.90)
BANDS = np.array([160.0, 400.0, 800.0, 1400.0, 2200.0, 3300.0, 4700.0, 6600.0, 9200.0])


def phase_motion(t, amount, rng):
    """Relative phase in radians for H2–H5, continuous across finger changes."""
    source = np.random.default_rng(stable_seed('violin-phase', rng.bit_generator.state))
    clock = np.arange(int(np.ceil(t[-1]*250))+2)/250.
    # Part of the motion is common to the radiating surface. Keep
    # excursions bounded and independent of the duration of a slur.
    def path():
        rates = np.r_[source.uniform(2.2, 6.3, 6), source.uniform(10., 23., 4)]
        phase = source.uniform(-np.pi, np.pi, len(rates))
        waves = np.sin(2.*np.pi*clock[:, None]*rates + phase)
        return waves[:, :6].sum(axis=1)/np.sqrt(3.) + .33*waves[:, 6:].sum(axis=1)/np.sqrt(2.)

    shared = path()
    u = np.clip(clock/.12, 0., 1.)
    fade = amount*u*u*(3.-2.*u)
    offsets = []
    for spread in (.105, .135, .18, .22):
        excursion = spread*(.6*shared + .8*path())
        offsets.append(fade*np.clip(excursion, -1.15, 1.15))
    return clock, offsets


def check_string(name):
    if not isinstance(name, str) or name not in ("auto", "phrase", *NAMES):
        raise ValueError("violin_string needs auto, phrase, G, D, A or E")
    return name


def _index(name, key):
    if check_string(name) in ("auto", "phrase"):
        return max(0, int(np.searchsorted(OPEN, key, side="right")) - 1)
    i = NAMES.index(name)
    if not OPEN[i] <= key <= OPEN[i] + (29 if i == 3 else 17):
        raise ValueError(f"{key} outside the calibrated range of violin_string {name}")
    return i


def _phrase_path(path, names, pitch):
    """Choose one string per written stop, preserving both knots of a held note."""
    # A note inside a slur occurs twice: once at the end of one change
    # and again at the start of the next. Do not shift midway through it.
    stops = []
    for i, (point, name) in enumerate(zip(path, names, strict=True)):
        key = pitch+point[1]
        if stops and stops[-1][0:2] == (key, name):
            continue
        stops.append((key, name, i))
    costs = {}
    back = []
    for key, name, i in stops:
        if name == 'phrase':
            options = [j for j, lower in enumerate(OPEN) if 0 <= key-lower <= (29 if j == 3 else 17)]
            if not options:
                raise ValueError(f"{key} outside the calibrated range of violin strings")
        else:
            options = [_index(name, key)]
        next_costs, parents = {}, {}
        for wire in options:
            stop = key-OPEN[wire]
            # Prefer stopped notes for expressive slurs. A fifth from
            # one stopped note to another fits across neighbouring strings.
            local = .075*max(0., stop-7.) + .028*stop + (.5 if stop == 0 else 0.)
            if not costs:
                next_costs[wire] = local
                parents[wire] = None
                continue
            prev_key = pitch+path[i-1][1]
            slide = path[i][0]-path[i-1][0] > .10
            choices = []
            for last, prior in costs.items():
                prev = prev_key-OPEN[last]
                span = abs(stop-prev) if stop and prev else 0.
                crossing = abs(last-wire)
                # Moving the hand by more than a fourth usually needs
                # a shift. An intentional glide favours the same string.
                shift = .045*span + (.10 if slide else .72)*max(0., span-5.)
                cost = prior+shift+crossing*(4. if slide else .92)+1.5*max(0, crossing-1)
                choices.append((cost, last))
            best, parents[wire] = min(choices)
            next_costs[wire] = local+best
        costs = next_costs
        back.append(parents)
    wire = min(costs, key=costs.get)
    result = [0]*len(path)
    end = len(path)
    for (_, _, start), parents in zip(reversed(stops), reversed(back), strict=True):
        result[start:end] = [wire]*(end-start)
        wire = parents[wire]
        end = start
    return result


def string_path(voice, default):
    """Resolve the string at each written knot of a connected phrase."""
    path = voice.params.get("bow_points")
    if not path:
        return [_index(voice.params.get("violin_string", default), voice.pitch)]
    choices = voice.params.get("_violin_strings", (voice.params.get("violin_string"),) * len(path))
    names = [default if name is None else name for name in choices]
    if 'phrase' in names:
        return _phrase_path(path, names, voice.pitch)
    return [
        _index(default if name is None else name, voice.pitch + point[1])
        for name, point in zip(choices, path, strict=True)
    ]


def crossings(voice, default, t, seconds, *, contact=False):
    """Windows for adjacent bow knots representing a quick change of string.

    Bound the overlap by the neighbouring pitch plateaus, preserving long
    written slides, same-string shifts, repeated notes and separate strokes.
    """
    points = voice.params['bow_points']
    wires = string_path(voice, default)
    turns = {turn[0] for turn in voice.params.get('_bow_turns', ())}
    windows = []
    for i, (left, right) in enumerate(zip(points[:-1], points[1:], strict=True)):
        if (wires[i] == wires[i+1]) != contact or left[1] == right[1] or right[0]-left[0] > .10:
            continue
        if contact and abs(left[1]-right[1]) < 2:
            continue
        center = (left[0]+right[0])/2.
        if any(abs(turn-center) < 1.e-8 for turn in turns):
            continue
        lower = (points[i-1][0]+left[0])/2. if i else 0.
        upper = (points[i+2][0]+right[0])/2. if i+2 < len(points) else voice.dur
        half = max(seconds/2., center-left[0])
        a = max(0, int(np.searchsorted(t, max(lower, center-half))))
        b = min(len(t)-1, int(np.searchsorted(t, min(upper, center+half))))
        if b-a < 3:
            continue
        u = np.linspace(0., 1., b-a+1)
        mix = u*u*(3.-2.*u)
        if contact:
            opened = OPEN[wires[i]] in (voice.pitch+left[1], voice.pitch+right[1])
            key = voice.pitch+left[1]
            free = any(j != wires[i] and key >= base and (key-base) % 12 == 0
                       for j, base in enumerate(OPEN))
            # A downward change can uncover the full vibrating length.
            # An unused string tuned to the outgoing note or its octave
            # can continue to radiate after the finger is raised.
            ring = 0.
            if left[1] > right[1]:
                if opened:
                    ring = 1. if free else .38
                elif key-OPEN[wires[i]] == 12 or (free and key >= OPEN[wires[i]]+12):
                    ring = .82
            limit = min(len(t), int(np.searchsorted(t, min(upper, center+.24))))
            windows.append((a, b, mix, opened, ring, center, limit))
        else:
            windows.append((a, b, mix))
    return windows


def contact_partial(partial, amplitude, phase, frequency, sr, windows, order, finger_ring=0.):
    """Damp the old standing wave as the finger changes the vibrating length."""
    for a, b, mix, opened, ring, center, limit in windows:
        elapsed = np.arange(b-a+1)/sr
        old = amplitude[a]*np.sin(phase[a]+2.*np.pi*frequency[a]*elapsed)
        new = amplitude[b]*np.sin(phase[b]+2.*np.pi*frequency[b]*(elapsed-elapsed[-1]))
        # An open string rings through more of the change. Upper partials
        # retain a little more bow drive while the fundamental re-locks.
        exponent = (1.95 if opened else 2.45) - .55*min(1., (order-1)/5.)
        residual = .15*4.*mix*(1.-mix)
        partial[a:b+1] = old*(1.-mix)**exponent + new*mix**exponent + partial[a:b+1]*residual
        if finger_ring and ring and order <= 3:
            # Match the outgoing phase, then let the bridge ring independently
            # of the new finger. Taper before the next change, even in runs.
            start = max(a, round((center-.022)*sr))
            samples = np.arange(start, limit)
            age = samples/sr-center
            onset = np.clip((age+.022)/.042, 0., 1.)
            fade = np.clip((limit-1-samples)/(.032*sr), 0., 1.)
            gain = onset**2*(3.-2.*onset)*fade**2*(3.-2.*fade)
            gain *= np.exp(-np.maximum(age, 0.)*(6.+5.*(order-1)))
            wave = np.sin(phase[a]+2.*np.pi*frequency[a]*(samples-a)/sr)
            partial[start:limit] += .35*finger_ring*ring*amplitude[a]*gain*wave/order


def crossing_pressure(value):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not -1. <= value <= 1.):
        raise ValueError('crossing_pressure must be in [-1,1]')
    return float(value)


def cross_partial(partial, amplitude, phase, frequency, sr, windows, pressure=0., order=1):
    """Continue both endpoint oscillators in phase, with no intervening sweep."""
    for a, b, mix in windows:
        elapsed = np.arange(b-a+1)/sr
        first = amplitude[a]*np.sin(phase[a]+2.*np.pi*frequency[a]*elapsed)
        second = amplitude[b]*np.sin(phase[b]+2.*np.pi*frequency[b]*(elapsed-elapsed[-1]))
        partial[a:b+1] = first*(1.-mix)+second*mix
        if pressure:
            # A lighter sweep unloads the fundamental first, leaving a
            # short bright contact. A firmer crossing sustains both tones.
            if order == 1:
                # The low G/D register can be dominated by H1. Preserve
                # some support there even when bow pressure is released.
                loss = np.interp(min(frequency[a], frequency[b]), (300., 425.), (2., 8.))
                depth = pressure*(4.5 if pressure > 0 else loss)
            else:
                depth = abs(pressure)*(4. if order < 4 else 3.)
            partial[a:b+1] *= 10.**(depth*4.*mix*(1.-mix)/20.)


def crossing_friction(noise, windows, pressure):
    """Local bow noise on the change of string, independent of the pitch path."""
    for a, b, mix in windows:
        noise[a:b+1] *= 10.**(abs(pressure)*7.*4.*mix*(1.-mix)/20.)


def response_names(voice, default, tables):
    """Keep unmeasured written stops on the fallback, even under vibrato."""
    path = voice.params.get("bow_points") or ((0., 0.),)
    names = [NAMES[i] for i in string_path(voice, default)]
    measured = {name: {r[0] for r in rows} for name, rows in tables.items()}
    return [name if voice.pitch + point[1] in measured.get(name, ()) else None
            for name, point in zip(names, path, strict=True)]


def _weights(voice, default, axis):
    """Choose from written notes, never from vibrato crossing an open string."""
    path = voice.params.get("bow_points")
    if not path:
        idx = _index(voice.params.get("violin_string", default), voice.pitch)
        return np.broadcast_to(np.eye(4)[idx], (len(axis), 4))
    indices = string_path(voice, default)
    knots = np.array([p[0] for p in path])
    k = np.clip(np.searchsorted(knots, axis), 1, len(path) - 1)
    u = np.clip((axis - knots[k - 1]) / (knots[k] - knots[k - 1]), 0.0, 1.0)
    w = (u * u * (3.0 - 2.0 * u))[:, None]
    basis = np.eye(4)[indices]
    return (1.0 - w) * basis[k - 1] + w * basis[k]


def _interp(x, knots, values):
    return np.column_stack([np.interp(x, knots, v) for v in np.asarray(values).T])


def irregularity(t, rng):
    """Band-limited by interpolation. No persistent detuning or free-running partials."""
    knots = np.arange(0.0, t[-1] + 0.15, 0.068)
    motion = rng.normal(size=(len(knots), 2))
    return _interp(t, knots, np.clip(motion, -2.5, 2.5))


@dataclass
class Bridge:
    t: np.ndarray
    gain: np.ndarray
    levels: np.ndarray
    drift: np.ndarray
    amplitude: np.ndarray


def attack_times(rows):
    """Initial velocity and attack clock in seconds, one lookup per stroke."""
    if not isinstance(rows, (tuple, list)) or len(rows) > 16:
        raise ValueError("attack_times needs up to 16 velocity/time pairs")
    result = []
    for row in rows:
        if (not isinstance(row, (tuple, list)) or len(row) != 2 or any(
                isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
                for x in row) or not 0 < row[0] <= 1 or not .01 <= row[1] <= .5
                or (result and row[0] <= result[-1][0])):
            raise ValueError("attack_times needs increasing velocities in (0,1] and times in [.01,.5]")
        result.append(tuple(map(float, row)))
    return tuple(result)


def onset_scale(gate, attack):
    return max(0.001, attack) / 0.12 * np.clip(gate / 0.95, 0.06, 1.0)


def release_clock(t, gate, release):
    """Elapsed seconds on the nominal chamber violin release clock."""
    tail = release * np.clip(.17+.6*gate, .2, 1.)
    return np.maximum(t-gate, 0.)*(.39/max(tail, 1.e-9))


def release_gains(age, final, strength):
    """Relative loss of upper modes and lingering low friction at bow lift."""
    depth = np.interp(final, DYNAMICS, (0., 6., 16., 24.))
    start = np.interp(final, DYNAMICS, (.09, .065, .045, .025))
    fraction = np.clip((age-start)/.135, 0., 1.)
    upper = -depth*fraction**2*(3.-2.*fraction)
    low = np.interp(age, (0., .045, .125, .24, .39), (0., 0., 4., 5., 0.))
    low *= np.interp(final, DYNAMICS, (1., 1., .85, 0.))
    return 10.**(strength*upper/20.), 10.**(strength*low/20.)


def envelope(t, gate, attack, release, initial, final, *, soft_entry=0., pressure_rise=0., lift=0.):
    """Relative dB for a sustained bow. Compress the gesture for short gates."""
    if gate <= 0:
        return np.zeros_like(t)
    rise = _interp(
        [initial],
        DYNAMICS,
        [
            (-22, -17.5, -16.2, -14.7, -14.0, -11.6, -9.2, -6.7, -3.4, 0.0),
            (-22, -17.5, -15.6, -12.4, -10.9, -8.3, -7.1, -4.4, -2.7, 0.0),
            (-22, -16.2, -13.3, -9.0, -7.2, -5.7, -4.0, -2.7, -1.6, 0.0),
            (-22, -14.0, -8.6, -5.9, -4.2, -3.1, -2.9, -1.9, -1.2, 0.0),
        ],
    )[0]
    scale = onset_scale(gate, attack)
    time = np.minimum(t, gate) / scale
    up = np.interp(time, (0.0, 0.016, 0.036, 0.061, 0.091, 0.136, 0.206, 0.306, 0.466, 0.72), rise)
    if soft_entry and initial < .65:
        # A light stroke takes longer to build pressure. Scale the gesture
        # with gate and attack, once per bow even when the string changes.
        depth = 5. * soft_entry * (1.-pressure_rise) * min(1., (.65-initial)/.15)
        u = time/.15
        up -= depth * np.exp(-u**1.5) * (1.-np.minimum(u/3., 1.)**6)
    if pressure_rise:
        # Bow engagement relative to the sustained level. A stronger
        # stroke reaches stable pressure earlier. Compress with the gate.
        depth = np.interp(initial, DYNAMICS, (13., 12., 10., 5.))
        tau = np.interp(initial, DYNAMICS, (.175, .16, .14, .115))
        rise_time = time/tau
        up -= pressure_rise*depth*np.exp(-rise_time**1.35)*(1.-np.minimum(rise_time/3., 1.)**6)
    fall = _interp(
        [final],
        DYNAMICS,
        [
            (0.0, -4.8, -8.8, -10.8, -17.9, -25.0, -60.0),
            (0.0, -5.4, -9.9, -13.6, -19.0, -28.0, -60.0),
            (0.0, -5.1, -10.8, -16.4, -26.8, -36.0, -60.0),
            (0.0, -3.0, -9.7, -18.3, -29.0, -40.0, -60.0),
        ],
    )[0]
    tail = release * np.clip(0.17 + 0.6 * gate, 0.2, 1.0)
    clock = t-gate
    if lift:
        # Preserve the last held sample and the end time. The low string
        # mode initially decays more slowly, then rejoins the usual curve.
        age = release_clock(t, gate, release)
        lag = np.interp(age, (0., .04, .08, .14), (0., .018, .021, 0.))
        # A gentle release keeps the string moving briefly. At the two
        # extremes only the relative balance of the components changes.
        hold = np.interp(final, DYNAMICS, (0., 1., .5, 0.))
        clock = clock-hold*lift*lag*tail/.39
    down = np.interp(clock, (-min(0.21, 0.21 * gate), 0., .1*tail, .2*tail, .44*tail, .7*tail, tail), fall)
    fade = np.clip(time / 0.006, 0.0, 1.0) * np.clip((gate + tail - t) / 0.003, 0.0, 1.0)
    return 0.88 * fade * 10.0 ** ((up + down) / 20.0)


def _capture(axis, touch, scale):
    """Friction excess in dB across the bridge bands during the initial slip.

    Derived from TU-Note attacks. Soft bows load the lower bands for
    longer. The brief broadband contact on firm strokes clears earlier.
    """
    times = axis / scale
    slow = np.interp(touch, DYNAMICS, (.24, .20, .105, .055))
    low = np.interp(touch, DYNAMICS, (12., 14., 12., 9.))
    high = np.interp(touch, DYNAMICS, (3., 6., 9., 7.))
    impulse = np.interp(touch, DYNAMICS, (2., 4., 9., 14.))
    tilt = np.linspace(low, high, len(BANDS)-1)
    transition = np.exp(-times / slow)[:, None] * tilt
    transition += impulse * np.exp(-times[:, None] / .035)
    return transition * np.clip((.55-times[:, None])/.15, 0., 1.)


def bridge(v, default, t, sr, hz, vel, amount, attack, rng, color, *, capture=0., rosin=0.):
    """Evaluate absolute frequency, harmonic order and stop distance every millisecond."""
    i = np.unique(np.r_[np.arange(0, len(t), max(1, round(sr * 0.001))), len(t) - 1])
    axis = t[i]
    wire = _weights(v, default, axis)
    key = v.pitch + 12.0 * np.log2(hz[i] / v.freq)
    velocity = np.broadcast_to(vel, t.shape)[i]
    force = (np.interp(velocity, DYNAMICS, np.arange(4)) - 1.6) / 1.6
    pos = np.clip(key - wire @ OPEN, 0.0, 29.0)
    stop = np.clip(1.0 - pos / 0.6, 0.0, 1.0)
    level = (
        np.array(vr.OFFSET)
        + _interp(key, REGISTER, vr.REGISTER)
        + wire @ vr.WIRE
        + _interp(velocity, DYNAMICS, vr.DYNAMIC)
        + stop[:, None] * vr.OPEN
    )
    # Velocity will also be applied in the common gain stage. Use the same
    # law outside the measured interval, with no division by a silent key.
    reference = np.clip(velocity, DYNAMICS[0], DYNAMICS[-1])
    trim = np.clip(level[:, 0] + 26.0 - 30.0 * np.log10(reference), -10.0, 7.0)
    if color:
        # A second, more even register. Retain the stroke-dependent component
        # and a fraction of the original string and position contrasts.
        neutral = np.asarray(vr.DYNAMIC)[2]
        adjustment = _interp(velocity, DYNAMICS, vr.DYNAMIC) - neutral
        flat = adjustment[:, 0] - 30.0 * np.log10(reference / 0.65)
        trim += 0.8 * color * (flat - trim)
        friction_db = _interp(key, (65.0, 73.0), (vr.BRIGHT_LOW, vr.BRIGHT_HIGH))
        level[:, 1:] += 0.9 * color * (friction_db + adjustment[:, 1:] - level[:, 1:])
    level[:, 1:] = np.clip(level[:, 1:], -62.0, -23.0)
    if capture:
        excess = _capture(axis, velocity[0], onset_scale(v.dur, attack))
        # A and E engage more cleanly in the Iowa and Good-sounds sets.
        # Read the starting string once; a later crossing is not a new stroke.
        strength = wire[0] @ np.array((1., 1., .70, .30))
        level[:, 1:] = np.minimum(-16., level[:, 1:] + capture*strength*excess)
    h = np.arange(1.0, min(80, int(0.47 * sr / np.min(hz))) + 1)
    f = hz[i, None] * h
    if rosin:
        # A stopped upper string has less coherent treble than its total
        # high-band energy suggests. The initial friction crosses the
        # string once per bow, even during a connected change of register.
        blend = rosin*np.clip((key-68.)/6., 0., 1.)
        light = np.clip((.65-velocity)/.30, 0., 1.)
        front = np.exp(-axis/(.09*onset_scale(v.dur, attack))) if not v.params.get('legato') else 0.
        excess = blend*(1.+.22*light)
        lift = (excess*(1.+.58*front))[:, None]*np.array((0., 0., 0., 1.5, 6., 8., 6., 5.))
        level[:, 1:] += np.minimum(lift, np.maximum(-16.-level[:, 1:], 0.))
    pitch = 69.0 + 12 * np.log2(f / 440.0)
    shape = np.interp(pitch, np.arange(55.0, 124.0, 0.5), vr.BODY)
    shape += np.interp(h, HARMONICS, vr.ORDER)
    shape += force[:, None] * (
        np.interp(h, ORDER, vr.FORCE) + np.interp(pitch, np.arange(55.0, 123.0, 3.0), vr.BRIGHTNESS)
    )
    shape += wire @ _interp(h, HARMONICS, np.asarray(vr.STRING).T).T
    shape += ((pos - 7.0) / 9.0)[:, None] * (wire @ _interp(h, ORDER, np.asarray(vr.POSITION).T).T)
    shape += force[:, None] * (wire @ _interp(h, ORDER, np.asarray(vr.TOUCH).T).T)
    if color:
        bright = np.interp(pitch, np.arange(55.0, 125.0, 2.5), vr.BRIGHT_BODY)
        bright += np.interp(h, (1, 2, 3, 4, 6, 9, 13, 20, 36), vr.BRIGHT_ORDER)
        shape += 0.85 * color * (bright - shape)
    shape = np.clip(shape, -24.0, 20.0) - np.clip((f - 9000.0) * 0.0017, 0.0, 17.0)
    # High partials build up after the low ones, especially on quiet bows.
    lag = np.interp(velocity[0], DYNAMICS, (8.0, 7.0, 5.0, 1.0))
    decay = np.exp(-axis / (0.078 * onset_scale(v.dur, attack)))
    shape -= lag * decay[:, None] * np.clip((f - 950.0) / 2500.0, 0.0, 1.0)
    if rosin:
        rolloff = np.interp(f, (3300., 4800., 5600., 9200.), (0., .7, 5.5, 6.))
        shape -= excess[:, None]*rolloff*(h > 1)
    # Normalize relative to a nominal pressure, so expressive overrides still act.
    base = 0.35 + sum(g / (1 + ((f - f0) / w) ** 2) for f0, w, g in [(460, 100, 0.9), (550, 90, 0.7), (2400, 700, 1.8)])
    base *= np.exp(-(h - 1) / (8 + 30 * 0.55 * velocity[:, None])) / h
    roll = np.clip((0.47 * sr - f) / (0.04 * sr), 0.0, 1.0)
    rms = np.sqrt(0.5 * np.sum((base * roll) ** 2 * 10.0 ** (shape / 10.0), axis=1))
    noise = irregularity(axis, rng) * amount
    drift = noise[:, 0] * np.interp(velocity, DYNAMICS, (2.75, 1.65, 1.65, 1.7))
    flutter = noise[:, 1, None] * np.minimum(1.6, 0.19 + 0.22 * np.log2(h))
    gain = 10.0 ** ((shape + flutter) / 20.0) * roll / np.maximum(rms[:, None], 0.1)
    return Bridge(axis, gain, 10.0 ** (level[:, 1:] / 20.0), drift, 10.0 ** (trim / 20.0))


@lru_cache(maxsize=12)
def _friction_filters(sr):
    """Overlapping linear-phase bands. Their amplitudes add through the crossovers."""
    centers = np.sqrt(BANDS[1:] * BANDS[:-1])
    knots = np.r_[0.0, 95.0, centers, 11200.0]
    axis = np.unique(np.r_[knots[knots < sr / 2], sr / 2])
    height = np.sqrt(0.5 * sr / np.diff(BANDS))
    curves = _interp(axis, knots, np.pad(np.diag(height), ((2, 1), (0, 0))))
    return tuple(firwin2(2 * max(8, round(0.008 * sr)) + 1, axis, row, fs=sr) for row in curves.T)


def air_mode(values):
    """A low body resonance excited by the broadband bow force."""
    if not isinstance(values, (tuple, list)) or len(values) not in (0, 4):
        raise ValueError("air_mode expects (Hz, Q, soft dB, loud dB) or ()")
    bounds = ((220., 360.), (4., 35.), (-60., -12.), (-60., -12.))
    for v, (lo, hi) in zip(values, bounds, strict=False):
        if (isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                or not lo <= v <= hi):
            raise ValueError("invalid air_mode resonance")
    return tuple(map(float, values))


@lru_cache(maxsize=32)
def _air_filter(sr, hz, q):
    # Two cascaded sections give the observed steep skirts. Normalize
    # the impulse energy once, independently of stroke duration and seed.
    b, a = biquad("bandpass", hz, sr, q)
    impulse = np.zeros(round(.5*sr))
    impulse[0] = 1.
    y = lfilter(b, a, lfilter(b, a, impulse))
    return b, a, np.sqrt(np.sum(y*y))


def entry_profile(rows):
    """Velocity, four common levels and four low-band offsets, in dB."""
    if not isinstance(rows, (tuple, list)) or len(rows) > 16:
        raise ValueError("entry_profile expects up to 16 rows")
    result = []
    for row in rows:
        if (not isinstance(row, (tuple, list)) or len(row) != 9
                or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
                       for v in row)
                or not 0 < row[0] <= 1 or (result and row[0] <= result[-1][0])
                or any(not -8 <= v <= 8 for v in row[1:5]) or any(not -12 <= v <= 12 for v in row[5:])):
            raise ValueError("entry_profile needs increasing velocities and bounded dB offsets")
        result.append(tuple(map(float, row)))
    return tuple(result)


def entry_gains(rows, t, gate, attack, pitch, velocity):
    """One pressure gesture per stroke, with no reset on a string crossing."""
    table = np.asarray(rows).T
    levels = np.array([np.interp(velocity, table[0], row) for row in table[1:]])
    strength = np.clip((pitch-69.)/5., 0., 1.)
    clock = t/onset_scale(gate, attack)
    anchors = (.020, .060, .115, .200, .500)
    return tuple(10.**(strength*np.interp(clock, anchors, np.r_[curve, 0.])/20.)
                 for curve in levels.reshape(2, 4))


def friction(white, t, profile, sr, *, air=(), freq=None, touch=None, low_gain=None):
    result = np.zeros_like(white)
    for i, (kernel, levels) in enumerate(zip(_friction_filters(sr), profile.levels.T, strict=True)):
        band = oaconvolve(white, kernel, mode="same") * np.interp(t, profile.t, levels)
        if air and i == 0:
            hz, q, soft, loud = air
            b, a, norm = _air_filter(sr, hz, q)
            mode = lfilter(b, a, lfilter(b, a, white))/norm
            level = np.interp(touch, (.35, .9), (soft, loud))
            # Keep the original broadband contact. Follow the pitch
            # path continuously during a slur into the upper register.
            mix = np.clip((freq-400.)/180., 0., 1.)
            band += mix*(.025/.016*10.**(level/20.)*mode)
        if i == 0 and low_gain is not None:
            band *= low_gain
        result += band
    return result


def disperse(wave, sr):
    """Short stable all-pass sections change the phase of a saw-like stack."""
    for hz, decay in ((465.0, 0.0022), (1170.0, 0.0018), (2620.0, 0.0011), (4150.0, 0.0009)):
        if hz < 0.43 * sr:
            r = np.exp(-1 / (decay * sr))
            a = [1.0, -2 * r * np.cos(2 * np.pi * hz / sr), r * r]
            wave = lfilter(a[::-1], a, wave)
    return wave
