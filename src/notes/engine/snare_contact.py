"""Coupled head, stick and snare contact in a close microphone."""

from bisect import bisect_right
from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfilt

from notes.engine.dsp import fade, filt
from notes.engine.hi_hat import unit
from notes.engine.snare_profiles import CENTRES, CLUB, LEVELS, NOISE_TIMES, STUDIO
from notes.ir.gm import GM_DRUM_NAMES


def contact_times(events, tempo, ctx):
    """Only explicit hand contact interferes with previous strokes."""
    marked = {}
    for event in events:
        pressure = event.param("snare_mute")
        if pressure is None:
            continue
        depth = unit(pressure, "snare_mute")
        if depth and event.vel:
            start = ctx.samples(tempo.seconds(event.time))
            marked[start] = max(marked.get(start, 0.0), depth)
    return sorted(marked.items())


def damp_earlier(y, event, at, marks, sr):
    """Keep attack continuity. A hand on the head removes stored energy."""
    if (event.param("sound") or GM_DRUM_NAMES.get(int(round(event.pitch)))) != "snare":
        return y
    j = bisect_right(marks, (at, 1.0))
    for when, pressure in marks[j:]:
        begin = when - at
        if begin >= len(y):
            break
        t = np.arange(len(y) - begin) / sr
        y[begin:] *= np.exp(-(pressure**2) * t / 0.012)
    return y


# Approximate SFZ midpoints and measured attack levels. A common output
# trim leaves room for accents. Extra low velocities fade to silence.
_KNOTS = (0.05, 0.20, 0.35, 0.50, 0.65, 0.80, 0.95, 1.0)
_LEVELS = {
    "club": (-42.0, -32.0, -27.0, -23.0, -19.0, -15.0, -11.0, -10.0),
    "bare": (-34.0, -25.0, -20.0, -17.0, -15.0, -13.0, -12.0, -11.0),
    "side": (-52.0, -43.0, -33.0, -27.0, -22.0, -15.0, -12.0, -11.0),
    "bare_side": (-39.0, -32.0, -28.0, -22.0, -18.0, -16.0, -15.0, -14.0),
    "half": (-54.5, -43.0, -36.0, -30.0, -24.0, -17.5, -14.5, -13.5),
    "bare_half": (-46.0, -38.0, -33.0, -28.5, -25.0, -21.0, -17.5, -16.0),
    "mute": (-57.0, -45.0, -35.0, -28.0, -23.0, -19.0, -18.0, -17.0),
    "bare_mute": (-57.0, -42.0, -36.0, -31.0, -27.0, -22.0, -20.0, -19.0),
    "rim": (-33.0, -26.0, -22.0, -17.0, -15.0, -14.0, -11.0, -10.0),
}


def _mix(a, b, u):
    return a + (b - a) * u


def _palm(free, partial, covered, amount):
    """Partial hand contact leaves the fundamental ringing, even at low level."""
    if amount <= 0.5:
        return _mix(free, partial, 2 * amount)
    return _mix(partial, covered, 2 * amount - 1)


def force(model, velocity, position, wires, rim, damping):
    """Pressure curve at a fixed velocity, not per-hit peak normalization."""
    v = velocity
    if model == "studio":
        level = np.interp(
            v,
            (0.05, 0.2, 0.29, 0.35, 0.4, 0.55, 0.72, 0.90, 1.0),
            (-45.0, -29.0, -24.0, -21.0, -17.6, -16.0, -12.0, -10.0, -8.0),
        )
        return level - 4.1 - 2.0 * position - 5.0 * damping + rim

    def at(k):
        return np.interp(v, _KNOTS, _LEVELS[k])

    # A rim accent cannot restore the resonance lost under the palm.
    # Apply pressure last, in the same order as in the excitation bank.
    open_head = _mix(at("club"), at("side"), position)
    active = _palm(_mix(open_head, at("rim"), rim), at("half"), at("mute"), damping)
    bare = _palm(_mix(at("bare"), at("bare_side"), position), at("bare_half"), at("bare_mute"), damping)
    return _mix(bare, active, wires) - 2.5


def _rim_weights(v, amount):
    """Vary the club head resonances before mixing the dry and wet paths."""
    if not amount:
        return LEVELS["rim"]
    weights = LEVELS["rim"].copy()
    # Relative modal excitation in dB from Virtuosity close rim hits.
    # Preserve the shorter stick transient and independent wire envelope.
    blend = np.clip((v-.35)/.53, 0., 1.)
    offsets = {334: 4.*blend, 487: -13.*blend, 628: 2.-24.*blend, 839: -5.+9.*blend}
    i = 0
    for hz, times in CLUB:
        if hz in offsets:
            weights[i:i+len(times)] *= 10.**(amount*offsets[hz]/20.)
        i += len(times)
    return weights


def _excitation(model, v, position, wires, rim, mute, rim_response=0.):
    soft, hard = LEVELS[model + "_soft"], LEVELS[model + "_hard"]
    weights = _mix(soft, hard, np.clip((v - 0.26) / 0.54, 0.0, 1.0))
    if model == "club":
        dry = _mix(LEVELS["bare"], LEVELS["bare_side"], position)
        dry = _palm(dry, LEVELS["bare_half"], LEVELS["bare_mute"], mute)
        wet = _mix(weights, LEVELS["side"], position)
        wet = _mix(wet, _rim_weights(v, rim_response if rim and wires and mute < .5 else 0.), rim)
        partial = _mix(LEVELS["half_soft"], LEVELS["half_hard"], np.clip((v - 0.26) / 0.50, 0.0, 1.0))
        wet = _palm(wet, partial, LEVELS["mute"], mute)
        return _mix(dry, wet, wires)
    # Transfer lower-head damping to the studio setup while keeping its
    # own resonance frequencies. The noise bank uses a common frequency grid.
    weights[:5] *= np.array([1.0, 1.0 - 0.3 * position, 1.0 + position, 1.0, 1.0])
    weights[7:] *= 1.0 + 0.42 * position
    weights[2] += 1.62 * (1.0 - wires)
    weights[3] += 0.11 * (1.0 - wires)
    bands = slice(-len(CENTRES) * len(NOISE_TIMES), None)
    weights[bands] = _mix(LEVELS["bare"][bands], weights[bands], wires)
    weights[bands] = _mix(weights[bands], LEVELS["rim"][bands], rim)
    weights[bands] = _mix(weights[bands], LEVELS["mute"][bands], mute)
    return weights


@lru_cache(maxsize=64)
def _noise_band(sr, center):
    return butter(2, (center * 0.78, min(center * 1.30, sr * 0.47)), btype="bandpass", fs=sr, output="sos")


def _modes(profile, weights, t, u, tune, v, wires, mute, rim, rng, sr):
    y = np.zeros_like(t)
    i = 0
    for j, (frequency, losses) in enumerate(profile):
        gains = weights[i : i + len(losses)]
        i += len(losses)
        # Keep the random draws of every other mode fixed when a mode
        # crosses zero gain during a pressure or position change.
        frequency *= tune * (1.0 + rng.normal(0.0, 0.0024 if j == 0 else 0.004))
        phase = rng.uniform(-np.pi, np.pi)
        amplitude = rng.uniform(0.93, 1.07)
        if frequency >= 0.44 * sr or not np.any(gains):
            continue
        envelope = np.zeros_like(t)
        for gain, tau in zip(gains, losses, strict=True):
            if gain == 0.0:
                continue
            rise = 0.00365 if j == 0 else 0.00088 if tau < 0.025 else 0.0027
            component = gain * (-np.expm1(-u / rise)) * np.exp(-u / tau)
            envelope += component * component
        if j == 0:
            # The stick pushes the head in a consistent direction. Allow
            # slight variation of the turnaround, not a random full cycle.
            travel = 0.00086 if profile is STUDIO else 0.00072
            phase = -0.25 - 2 * np.pi * frequency * travel + 0.075 * phase
            # Release the opposing head sooner as the wires tighten.
            if profile is CLUB:
                frequency *= (226.0 - 1.5 * wires - 3.0 * mute) / 230.0
            kick = (0.006 + 0.033 * wires + 0.037 * mute) * (0.79 + 0.42 * v)
            phi = 2.0 * np.pi * frequency * (t - kick * 0.019 * np.expm1(-t / 0.019))
            if profile is STUDIO:
                envelope *= np.exp(-u * mute * 148.0)
        else:
            phi = 2.0 * np.pi * frequency * t
            if profile is STUDIO:
                envelope *= np.exp(-u * mute * 58.0) * (1.0 + 1.1 * rim)
        y += np.sin(phi + phase) * np.sqrt(envelope) * amplitude
    return y


def _contact(weights, u, rng, sr, brightness, wire_tau, settle=0., bloom=0., velocity=0.):
    """Energy of the initial crack, rebounds and diffuse wire buzz in each band."""
    noise = np.zeros_like(u)
    times = np.asarray(NOISE_TIMES)
    if bloom:
        # A soft stroke takes longer to excite the wires fully. Work on
        # noise-band power only and leave the phase of the heads alone.
        soft = np.clip((.8-velocity)/.5, 0., 1.)
        wire_db = np.interp(u, (0., .0016, .003, .007, .011, .015, .034, .065, .105, .17),
                            (-11., -10., 3.-4.*soft, 1.-3.*soft, 5.+2.*soft, 1.+soft,
                             2.*soft, 1.+3.*soft, 2.+3.*soft, 0.))
        buzz_db = np.interp(u, (0., .004, .009, .03, .065, .11, .16),
                            (-1.5, -1.5, -.8, -.9, 0., .6, 0.))
    states = []
    for j, tau in enumerate(times):
        if j == len(times) - 1:
            # The wires can catch and release again after the first click.
            states.append((u / 0.022) ** 3.1 * np.exp(3.1 * (1.0 - u / 0.022)))
            continue
        rise = 0.00012 if j == 0 else 0.00135 if j == 1 else 0.003
        states.append(np.square(np.expm1(-u / rise) * np.exp(-u / tau)))
    weights = weights[-len(CENTRES) * len(times) :].reshape(len(CENTRES), len(times))
    for k, center in enumerate(CENTRES):
        if center >= sr * 0.45:
            continue
        excitation = rng.standard_normal(len(u))
        if not np.any(weights[k]):
            continue
        filt_noise = sosfilt(_noise_band(sr, center), excitation)
        envelope = sum(g * g * state for g, state in zip(weights[k], states, strict=True) if g > 0.0)
        if settle and center >= 4690:
            # Move high-band energy from the stick pulse into the short buzz.
            depth = np.interp(center, (4690, 6750, 9150, 12300), (1., 4., 9., 11.))
            db = np.interp(u, (0., .003, .006, .009, .015, .08, .14, .2),
                           (0., 0., -6., -4., depth, depth, .3*depth, 0.))
            envelope *= 10.**(settle*db/10.)
        if bloom and center >= 2230:
            color = buzz_db if center < 4690 else .5*(buzz_db+wire_db) if center == 4690 else wire_db
            envelope *= 10.**(bloom*color/10.)
        noise += filt_noise * np.sqrt(envelope) / np.sqrt(2.0 * center * 0.52 / sr)
    if brightness:
        noise += brightness * filt(noise, "highpass", min(3900.0, 0.36 * sr), sr, 0.7) * np.exp(-u / wire_tau)
    return noise


def _pulse(model, v, point, pressure, rim, u):
    """Relative contact levels before the existing 25 ms force calibration."""
    hard = np.clip((v-.35)/.45, 0., 1.)
    if model == "studio":
        db = (3.+2.*hard, 4.+hard, 2., 2., -.5, .5)
    else:
        centre = np.array([5.5, 2.+2.*hard, 3.5, -3.-3.*hard, 1., 0.])
        outer = np.array([13., 7., 1., 2., 0., -.5])
        half = np.array([6., 4., 1., -.5, 2.5, 1.])
        closed = np.array([-2., -4., -3.*hard, -4., 4., 0.])
        edge = np.array([-10., -9., 0., 5., 2., 0.])
        head = (1.-point)*centre + point*outer
        if pressure <= .5:
            hit = head + 2.*pressure*(half-head)
        else:
            hit = half + (2.*pressure-1.)*(closed-half)
        db = hit + rim*(edge-hit)
    return np.interp(u, (.0004, .0011, .00185, .0028, .00425, .0065, .009), (*db, 0.))


def strike(kit, sr, rng, velocity, position, mute):
    """Synthetic close hit, including its response to the drum tuning."""
    v = float(np.clip(velocity, 0.0, 1.0))
    t = np.arange(max(1, round(0.98 * sr * kit.decay))) / sr
    if not v:
        return np.zeros_like(t)
    model = kit.snare_model
    u = t / kit.decay
    wires = float(np.clip(kit.wires / 0.8, 0.0, 1.0))
    rim = float(np.clip(kit.rimshot, 0.0, 1.0)) ** 2
    pressure = mute if model == "club" else mute**3
    point = position
    if model == "studio":
        # Approximation for the close pair without hand-muted measurements.
        point += 0.44 * (1.0 - position) * 4.0 * mute * (1.0 - mute)
    profile = CLUB if model == "club" else STUDIO
    weights = _excitation(model, v, point, wires, rim, pressure, kit.rim_response)
    head = _modes(profile, weights, t, u, 2.0 ** (kit.tune / 12.0), v, wires, pressure, rim, rng, sr)
    brightness = kit.wire_brightness * wires + max(0.0, kit.wires - 0.8)
    settle = kit.snare_settle * (1.-rim)
    bloom = kit.wire_bloom*wires*(1.-rim)*(1.-mute)**2
    if bloom:
        # A small secondary rise of the lower membrane as the wires settle.
        head *= 10.**(bloom*np.interp(u, (.023, .06, .095, .14, .2), (0., 1.4, .9, .45, 0.))/20.)
    noise = _contact(weights, u, rng, sr, brightness, kit.wire_tau, settle*wires*(1.-pressure)**2, bloom, v)
    signal = head + noise
    if settle and model == "club" and pressure:
        # A resting hand damps the head after the first stick contact.
        close = np.clip((u-.006)/.014, 0., 1.)
        contact = pressure**2 * (wires + (1.-wires)*max(0., 2.*pressure-1.))
        signal *= 10.**(-settle*contact*(7.-2.*wires)*close*close*(3.-2.*close)/20.)
    # The peak of membrane response occurs after initial stick contact.
    if model == "studio":
        signal *= 1.0 + 0.31 * np.exp(-(((u - 0.007) / 0.004) ** 2))
    if kit.stick_pulse:
        n = np.searchsorted(u, .009)
        db = _pulse(model, v, point, pressure, rim, u[:n])
        # Redistribute energy within the contact without changing the
        # resonant tail. Taper the compensation back to unity at 9 ms.
        pulse = signal[:n]
        weight = np.clip((.009-u[:n])/.005, 0., 1.)
        power = pulse*pulse*weight
        factor = np.exp(kit.stick_pulse*db*(np.log(10.)/10.))
        total = (power*factor).sum()
        if total:
            pulse *= np.sqrt((1.-weight)+weight*factor*(power.sum()/total))
    level = force(model, v, point, wires, rim, pressure)
    start = signal[: max(1, round(0.025 * sr * kit.decay))]
    if kit.snare_low_mode:
        # 116 Hz component observed on the studio close pair. Preserve
        # the 25 ms level anchor, without consuming another noise draw.
        amount = kit.snare_low_mode * (1.-mute) * (1.-rim) * (.135-.05*v)
        amplitude = amount * np.sqrt(np.mean(start*start))
        low = -np.expm1(-u/.005) * np.exp(-u/.020)
        signal += amplitude * low * np.sin(2*np.pi*116.*t)
    anchor = max(np.sqrt(np.mean(start * start)), 1.0e-7)
    signal *= 10.0 ** (level / 20.0) * min(1.0, v / 0.05) / anchor
    return kit.level * fade(signal, sr, fade_out=min(0.025 * kit.decay, 0.03))
