"""Close-miked drums. Procedural shell resonances, falling tension and impact.

Numerical calibration uses single strikes from MuldjordKit 3, Lars Muldjord
(CC BY 4.0). Drum samples provided by DrumGizmo.org.
https://www.drumgizmo.org/wiki/doku.php?id=kits:muldjordkit
See tools/shell_audit.py. No sampled amplitudes, phases or IR in playback.
"""

from __future__ import annotations

import numpy as np

from notes.engine.dsp import filt

# Floor frequency (Hz), fast and slow excess (Hz with velocity dependence),
# time constants (s), saturation exponent. Calibrated at normal tuning.
PITCH = {
    "tom_hi": (112.4852, 3.3183, 36.9943, 17.8218, 15.8785, 0.0442, 0.1998, 4.0),
    "tom_mid": (84.9675, 0.2717, 34.4327, 14.2029, 23.9045, 0.0251, 0.1731, 4.0),
    "tom_lo": (80.8825, 4.5837, 31.8027, 4.0306, 18.5490, 0.0441, 0.2142, 3.6482),
    "tom_floor": (61.3110, 3.8864, 6.8292, 3.6262, 15.8795, 0.0366, 0.3050, 1.6434),
}
# Total early loss (dB), late rate (dB/s) and early time constant (s).
# Each pair gives a soft-strike intercept and dynamic slope.
LOSS = {
    "tom_hi": (7.3988, 6.3473, 16.0468, -2.9356, 0.0300, 0.1300),
    "tom_mid": (14.0, 9.4077, 9.3012, -1.0196, 0.2709, -0.05),
    "tom_lo": (4.2570, 10.7782, 16.6861, 1.2543, 0.1247, -0.05),
    "tom_floor": (2.438, 4.8518, 16.6535, 0.1081, 0.1117, 0.13),
}
# Effective partials. Rest frequency, relative amplitude, time constant
# and fraction of the striking head's glide. Some are nearly stationary.
RESONANCES = {
    "tom_hi": (
        (190.0, 0.07, 0.23, 0.70),
        (225.0, 0.13, 0.14, 1.0),
        (258.0, 0.025, 0.26, 0.08),
        (317.0, 0.067, 0.24, 0.43),
        (341.0, 0.08, 0.20, 0.32),
        (356.0, 0.10, 0.195, 0.44),
        (378.0, 0.105, 0.18, 0.57),
        (428.0, 0.11, 0.16, 0.38),
        (470.0, 0.067, 0.115, 0.22),
        (514.0, 0.08, 0.086, 0.18),
        (550.0, 0.07, 0.09, 0.19),
        (590.0, 0.06, 0.08, 0.23),
    ),
    "tom_mid": (
        (112.0, 0.067, 0.23, 0.16),
        (141.0, 0.126, 0.31, 0.89),
        (171.0, 0.081, 0.19, 0.91),
        (201.0, 0.1, 0.17, 0.72),
        (228.0, 0.096, 0.18, 0.66),
        (268.0, 0.165, 0.17, 0.29),
        (321.0, 0.09, 0.16, 0.42),
        (353.0, 0.07, 0.15, 0.54),
        (380.0, 0.12, 0.15, 0.22),
        (409.0, 0.076, 0.125, 0.36),
        (463.0, 0.099, 0.088, 0.29),
        (510.0, 0.055, 0.10, 0.41),
    ),
    "tom_lo": (
        (103.0, 0.072, 0.22, 0.21),
        (136.0, 0.147, 0.30, 0.90),
        (162.0, 0.085, 0.18, 0.92),
        (186.0, 0.15, 0.22, 0.39),
        (217.0, 0.085, 0.16, 0.48),
        (236.0, 0.151, 0.31, 0.49),
        (254.0, 0.08, 0.21, 0.56),
        (285.0, 0.118, 0.25, 0.49),
        (329.0, 0.076, 0.18, 0.51),
        (363.0, 0.091, 0.15, 0.44),
        (399.0, 0.08, 0.14, 0.29),
        (452.0, 0.065, 0.11, 0.21),
    ),
    "tom_floor": (
        (80.0, 0.078, 0.17, 0.39),
        (102.0, 0.24, 0.31, 0.90),
        (125.0, 0.082, 0.22, 0.5),
        (143.0, 0.165, 0.34, 0.65),
        (181.0, 0.325, 0.28, 0.46),
        (200.0, 0.17, 0.23, 0.19),
        (221.0, 0.17, 0.26, 0.15),
        (257.0, 0.095, 0.20, 0.22),
        (282.0, 0.08, 0.154, 0.23),
        (317.0, 0.073, 0.143, 0.19),
        (336.0, 0.054, 0.116, 0.17),
        (534.0, 0.06, 0.094, 0.1),
    ),
}
SHELLS = frozenset((*PITCH, "kick"))
LEVEL = {
    "tom_hi": (0.1901, 0.625),
    "tom_mid": (0.1658, 0.817),
    "tom_lo": (0.2171, 1.013),
    "tom_floor": (0.1574, 0.921),
    "kick": (0.1641, 1.017),
}


def _attack(t, sr, rng, center, tau, amount):
    """Damped, finite-width bursts. Their spectrum is independent of head tuning."""
    n = min(len(t), max(2, round(10 * tau * sr)))
    if not n or not amount:
        return np.zeros(n)
    noise = filt(rng.standard_normal(n), "bandpass", min(center, 0.39 * sr), sr, 0.95)
    noise = filt(noise, "lowpass", min(center * 1.9, 0.43 * sr), sr, 0.8)
    noise /= max(1.0e-10, float(np.sqrt(np.mean(noise**2))))
    env = np.exp(-t[:n] / tau) * (-np.expm1(-t[:n] / 0.00022))
    return noise * env * amount


def _add(y, x):
    y[: len(x)] += x


def _alias(freq, sr):
    return float(np.clip((0.46 - freq / sr) / 0.07, 0.0, 1.0))


def _late_shell(y, name, sr, t, u, rng, k, d, damping, position, ring_db=0.):
    """Weakly moving shell and air modes that outlast the first membrane transient."""
    # Frequency ranges, mode count, starting level and dB lost per second.
    bands = [(565.0, 870.0, 7, -25.0, 57.0), (910.0, 1470.0, 8, -31.0, 71.0), (1520.0, 2860.0, 9, -38.0, 93.0)]
    if name == "tom_floor":
        bands.insert(0, (350.0, 530.0, 5, -25.0, 37.0))
    for lo, hi, count, db, rate in bands:
        if lo == 910.:
            db += ring_db
        rate *= (lo / 440.0) ** (0.35 * (damping - 1.6))
        m = min(len(t), max(1, round(75.0 * sr * d / rate)))
        gain = 0.64 * (0.82 + 0.52 * position) * 10.0 ** (db / 20.0) / np.sqrt(count)
        if name in ("tom_mid", "tom_floor", "tom_lo"):
            gain *= {"tom_mid": 1.35, "tom_floor": 1.65, "tom_lo": 1.26}[name]
        # Stratified modes prevent large random gaps in any small drum.
        for j in range(count):
            hz = k * (lo + (hi - lo) * (j + rng.uniform(0.22, 0.78)) / count)
            level = gain * _alias(hz, sr) * rng.uniform(0.74, 1.26)
            loss = rate * rng.uniform(0.89, 1.11)
            angle = 2 * np.pi * hz * t[:m] + rng.uniform(-np.pi, np.pi)
            y[:m] += level * np.sin(angle) * np.exp(-(0.05 * np.log(10.0)) * loss * u[:m])


# Floor tom close mic, odd-numbered hits. Late frequency, fast and slow
# lifetimes in seconds, slow amplitude shares at normalized hits 0, .4, 1.
_FLOOR_RING = {
    102.: (98.5, .182, 1.49, (.43, .42, .15)),
    143.: (140., .274, 1.28, (.54, .14, .10)),
    181.: (180., .126, .94, (1., .25, .075)),
    221.: (217., .137, 1.16, (.43, .18, .13)),
}


def _floor_tail(time, phase, mode, strength, amount, damp, life, turn, decay):
    """Split the ringing head into a prompt decay and a slowly relaxing mode."""
    late, fast, slow, shares = _FLOOR_RING[mode]
    age = np.maximum(0., time-.1)
    weight = np.interp(strength, (0., .4, 1.), shares)
    split = ((1.-weight)*np.exp(-damp*age/fast) + weight*np.exp(-damp*age/slow))
    # Integrate a frequency offset that starts at zero at the boundary.
    drift = age + .30*np.expm1(-age/.30)
    angle = phase + amount*turn*(late-mode)*decay*drift
    gate = np.clip((3.65-time)/.18, 0., 1.)
    split *= np.exp(-damp*.1/life)*gate**2*(3.-2.*gate)
    ordinary = np.exp(-(damp/life)*time)
    return angle, np.where(age > 0., ordinary + amount*(split-ordinary), ordinary)


def _match_impact(original, shaped):
    """Fade to the untouched ring with equal energy over the normalization gate."""
    weight = np.clip(np.linspace(4., 0., len(original)), 0., 1.)
    weight = weight**2*(3.-2.*weight)
    attack = weight*shaped
    ring = (1.-weight)*original
    # Solve ||gain*attack + ring||² = ||original||² for the positive gain.
    a = attack @ attack
    if a < 1.e-20:
        return original
    b = attack @ ring
    remaining = max(0., original @ original - ring @ ring)
    return ring + attack*((np.sqrt(b*b+a*remaining)-b)/a)


def _tom(kit, name, sr, rng, v, k, d, position):
    t = np.arange(max(1, round(sr * 3.65 * d))) / sr
    u = t / d
    x = np.clip((v - 0.2) / 0.8, 0.0, 1.0)
    touch = 1.0 - kit.tom_velocity_glide * (1.0 - x)
    f, fast, slope, slow, rise, t1, t2, curve = PITCH[name]
    a = (fast + slope * touch) * kit.tom_glide / 0.22
    b = (slow + rise * (1.0 - (1.0 - touch) ** curve)) * kit.tom_glide / 0.22
    t1 *= kit.tom_glide_time / 0.08
    t2 *= kit.tom_glide_time / 0.08
    # Analytic integral, so the glide reaches the fitted pitch at the
    # correct instant even when decay or sample rate changes.
    glide = -a * t1 * np.expm1(-t / t1) - b * t2 * np.expm1(-t / t2)
    detune = 1.0 + rng.normal(0.0, 0.0024)
    turn = 2 * np.pi * k * detune
    loss, extra, rate, speed, tau, change = LOSS[name]
    bottom = name == "tom_floor"
    contact = kit.floor_contact if bottom else 0.
    # Soft floor tom strokes ring longer after the initial contact.
    # Keep the pitch glide independent of this extra decay control.
    rate *= 1. - contact * .24 * np.exp(-x/.12)
    prompt = (loss + extra * x) * np.exp(-u / (tau + change * x))
    envelope = 10.0 ** ((prompt - loss - extra * x - (rate + speed * x) * u) / 20.0)
    central = 1.28 - 0.8 * position
    carrier = turn * (f * t + glide) + rng.uniform(-np.pi, np.pi)
    y = central * np.sin(carrier) * envelope * _alias((f + a + b) * k * detune, sr)
    # A small splitting of the primary creates slow beating on exposed tails.
    y += (
        0.078
        * central
        * np.sin(carrier + 2 * np.pi * rng.uniform(0.8, 2.1) * t)
        * envelope
        * _alias((f + a + b) * k * 1.04, sr)
    )
    if bottom and kit.floor_ring:
        # A soft stroke transfers more of its late energy out of the
        # fundamental. Keep the attack and its frequency glide intact.
        transfer = np.clip((u-.1)/.42, 0., 1.)
        loss_db = np.interp(x, (0., .3, .65, 1.), (3.8, 2.4, .45, 0.))
        y *= 10.**(-kit.floor_ring*loss_db*transfer**2*(3.-2.*transfer)/20.)
    # Damping changes the upper partials without speeding up the fundamental.
    for j, (freq, level, life, share) in enumerate(RESONANCES[name]):
        hz = freq * rng.uniform(0.995, 1.005)
        peak = hz * (1.0 + share * (a + b) / f) * k * detune
        damp = (hz / f) ** (0.55 * (kit.tom_damping - 1.6))
        m = min(len(t), max(1, round(9.0 * life * d * sr / damp)))
        ring = bottom and kit.floor_ring and freq in _FLOOR_RING
        if ring:
            m = len(t)
        phase = turn * hz * (t[:m] + (share / f) * glide[:m]) + rng.uniform(-np.pi, np.pi)
        gain = level * rng.uniform(0.8, 1.2) * _alias(peak, sr) * (0.78 + 0.36 * x)
        if name == "tom_hi" and freq >= 341.0:
            gain *= 0.58
        gain *= 1.0 + (0.5 + 0.48 * np.cos(j * 2.36)) * (position - 0.35)
        if ring:
            phase, fall = _floor_tail(u, phase, freq, x, kit.floor_ring, damp, life, turn, d)
            partial = gain * np.sin(phase) * fall
        else:
            partial = gain * np.sin(phase) * np.exp(-(damp / life) * u[:m])
        if bottom and kit.floor_rebound and freq in (143., 257.):
            # The first few cycles radiate more strongly than the steady
            # shell ring. Retain the same pitch glide and long decay.
            boost = 2.1-.95*x if freq == 143. else 2.7
            partial *= 1. + kit.floor_rebound*boost*np.exp(-u[:m]/.055)
        y[:m] += partial
    # Short higher resonances become denser as the requested mode count grows.
    count = 20 + kit.tom_modes - 7
    amount = (0.6 + position) * (0.57 + 0.6 * v) * np.sqrt(20.0 / count)
    # Raise the short skin modes and contact noise together. Leave the
    # fundamental, pitch glide and long shell resonances independent.
    strike_gain = 10. ** (.2 * kit.floor_strike) if bottom else 1.
    amount *= strike_gain
    if bottom:
        amount *= 1. + .115*kit.floor_rebound
    for _ in range(count):
        hz = rng.uniform(490.0, 1610.0) * k
        life = 0.081 * (700 * k / hz) ** (0.62 * kit.tom_damping)
        m = min(len(t), max(1, round(7.0 * life * d * sr)))
        level = 0.037 * amount * rng.uniform(0.72, 1.28) * _alias((1.0 + 0.1 * (a + b) / f) * hz, sr)
        phase = 2 * np.pi * hz * (t[:m] + 0.1 * glide[:m] / f) + rng.uniform(0.0, 2 * np.pi)
        y[:m] += level * np.sin(phase) * np.exp(-u[:m] / life)
    ring_db = contact * np.interp(x, (0., .18, .52, 1.), (-2., 2.5, 5.5, 6.))
    _late_shell(y, name, sr, t, u, rng, k, d, kit.tom_damping, position, ring_db)
    y *= -np.expm1(-t / 0.0017)
    impact = kit.floor_impact if bottom else 0.
    if impact:
        # Let the pressure pulse lead the incoherent head modes.
        n = min(len(y), max(1, round(.1*sr*min(d, 1.))))
        delta = -.78*impact*np.exp(-(t[:n]*k/.0065)**2)*y[:n]
    # Skin contact, stick and a short burst of air inside the shell.
    # Contact sends a compression wave through the head before its lowest
    # mode dominates. Vary the width of the impulse with tension.
    push = {"tom_hi": 0.73, "tom_mid": 1.37, "tom_lo": 1.15, "tom_floor": 1.75}[name]
    push *= 1. + contact * np.interp(x, (.65, 1.), (.65, .35))
    strike = (201.0 if bottom else 292.0) * rng.uniform(0.91, 1.09) * k * (0.84 + 0.24 * v)
    m = min(len(t), max(1, round(0.04 * sr * d)))
    life = .0049 + .003 * contact
    pulse = -np.sin(2.0 * np.pi * strike * t[:m]) * np.exp(-u[:m] / life)
    if bottom and kit.floor_rebound:
        # A second pressure maximum follows the tip impact in the close mic.
        echo = np.interp(u[:m], (0., .003, .006, .012, .018, .028), (0., 0., 4., 4., 1., 0.))
        pulse *= 10.**(kit.floor_rebound*echo/20.)
    if impact:
        # The tip drives a shorter first cycle as the strike hardens.
        hz = strike + impact*.85*(k*(215.+10.*x)-strike)
        stop = min(n, m)
        clock = t[:stop]*k
        shaped = -np.sin(2.*np.pi*hz*t[:stop])*np.exp(-u[:stop]/life)
        if kit.floor_rebound:
            shaped *= 10.**(kit.floor_rebound*echo[:stop]/20.)
        # The compression and release lobes respond differently to touch.
        rise = -np.expm1(-(clock/.0016)**2)
        first = np.exp(-((clock-.0034)/.00115)**2)
        second = np.exp(-((clock-.0056)/.00125)**2)
        load = np.interp(x, (.15, .55, 1.), (0., .85, 1.))
        force = rise*(1.+(.61-.85*load)*first+(.65*load-.25)*second)
        shaped *= 1.+impact*(force-1.)
        delta[:stop] += push*(shaped*_alias(hz, sr)-pulse[:stop]*_alias(strike, sr))
    y[:m] += push * pulse * _alias(strike, sr)
    hardness = (0.84 + 0.48 * position) * (1.22 if bottom else 1.0)
    hardness *= strike_gain
    _add(y, _attack(t, sr, rng, 545.0, 0.021 * d, 0.23 * (0.65 + 0.55 * v) * strike_gain))
    if name != "tom_hi":
        _add(y, _attack(t, sr, rng, 740.0, 0.005 * d, 0.36 * (0.63 + 0.53 * v) * strike_gain))
    middle = _attack(t, sr, rng, 1920.0, 0.022 * d, 0.127 * (0.44 + 0.82 * v) * hardness)
    top = _attack(t, sr, rng, 5100.0, 0.007 * d, 0.31 * (0.18 + 0.92 * v) * hardness)
    if bottom and kit.floor_rebound:
        # A bright first contact, a short dip as the stick lifts and a
        # weaker, longer high band. Keep the two head oscillators independent.
        depth = kit.floor_rebound
        times = (0., .003, .006, .012, .023, .04, .075, .12, .17, .205)
        tilt = np.interp(u[:len(middle)], times, (4., 4., -2., -2., -2., 1., 7., 10., 4., 0.))
        middle *= 10.**(depth*tilt/20.)
        edge = np.interp(u[:len(top)], times[:6], (1., 1., -6., -6., -1., 0.))
        top *= 10.**(depth*edge/20.)
        air = _attack(t, sr, rng, 6500., .034*d, .032*hardness*depth*(.55+.6*v))
        air *= -np.expm1(-u[:len(air)]/.025)
        _add(y, air)
        # The close-hit normalization below includes the extra impact
        # energy. Recover the relative ring gradually after its 100 ms gate.
        recovery = np.clip((u-.1)/.32, 0., 1.)
        y *= 10.**(.95*depth*recovery**2*(3.-2.*recovery)/20.)
    _add(y, middle)
    _add(y, top)
    if impact:
        # Compliance limits the initial pressure more on the return
        # stroke of a hard hit. Scale the knee with local head energy.
        shaped = y[:n]+delta
        rms = np.sqrt(np.mean(shaped**2)+1.e-16)
        ceiling = np.where(shaped > 0., 4.9-2.0*load, 3.45+.45*load)
        span = rms*(ceiling-1.8)
        excess = np.maximum(0., np.abs(shaped)-1.8*rms)
        depth = impact*np.clip((.05-u[:n])/.02, 0., 1.)
        shaped -= depth*np.sign(shaped)*(excess-span*np.tanh(excess/span))
        shaped = filt(shaped, "highpass", 34.0*k, sr, 0.64)
    y = filt(y, "highpass", 34.0 * k, sr, 0.64)
    if impact:
        y[:n] = _match_impact(y[:n], shaped)
    return y


def _kick(kit, sr, rng, v, k, d, position):
    t = np.arange(max(1, round(1.26 * d * sr))) / sr
    u = t / d
    stiff = 1.0 + 0.21 * (v - 0.6)
    detune = rng.uniform(0.981, 1.019)
    w = 2 * np.pi * k * detune
    # Short air pulse under the beater, then the front head and the shell.
    angle = 64.0 * stiff * t - 14.0 * v * 0.009 * np.expm1(-t / 0.009)
    y = np.sin(w * angle) * np.exp(-((u / 0.014) ** 2)) * _alias(85.0 * k, sr)
    y += 0.28 * np.sin(w * 35.0 * t) * np.exp(-u / 0.043) * _alias(36.0 * k, sr)
    y *= -np.expm1(-t / 0.0018)
    y *= np.exp(-np.maximum(u - 0.028, 0.0) * (kit.kick_damping / 1.3) / 0.19)
    body = kit.kick_body / 0.3
    for hz, level, tau in (
        (31.0, 0.072, 0.109),
        (53.0, 0.009, 0.31),
        (74.0, 0.044, 0.121),
        (89.0, 0.082, 0.045),
        (129.0, 0.052, 0.034),
        (176.0, 0.027, 0.023),
        (221.0, 0.011, 0.020),
    ):
        angle = w * hz * (t - 0.006 * v * np.expm1(-t / 0.028)) + rng.uniform(-np.pi, np.pi)
        decay = (hz / 74.0) ** (0.35 * (kit.kick_damping - 1.3))
        y += (
            body
            * level
            * rng.uniform(0.86, 1.14)
            * np.sin(angle)
            * np.exp(-u * decay / tau)
            * _alias(1.24 * hz * k, sr)
        )
    y = filt(y, "highpass", 22.0 * k, sr, 0.67)
    y = filt(y, "lowpass", 240.0 * k, sr, 0.67)
    # Felt, initial slap and short bright rebound. Higher tension brightens contact.
    click = kit.click / 0.6 * (0.13 + 1.4 * v**1.8) * (0.85 + position)
    _add(y, _attack(t, sr, rng, 630.0, 0.0025 * d, 0.067 * (0.4 + 0.6 * v) * kit.click))
    _add(y, _attack(t, sr, rng, 3050.0, 0.005 * d, 0.157 * click))
    _add(y, _attack(t, sr, rng, 3550.0, 0.024 * d, 0.010 * click))
    if kit.kick_rebound:
        # A short membrane response and beater friction as the head
        # springs back. The two begin within the original strike.
        amount = kit.kick_rebound
        m = min(len(t), max(1, round(.18 * d * sr)))
        lift = -np.expm1(-u[:m] / .002)
        for hz, gain, life in ((377., .031, .019), (435., .024, .014), (990., .022, .012)):
            freq = k * hz * rng.uniform(.98, 1.02)
            phase = 2*np.pi*freq*t[:m] + rng.uniform(-np.pi, np.pi)
            y[:m] += amount * gain * lift * np.exp(-u[:m]/life) * np.sin(phase) * _alias(freq, sr)
        delay = round(.009 * sr * d)
        _add(y[delay:], _attack(t[delay:] - delay/sr, sr, rng, 2100., .011*d, .042*click*amount))
    return y


def hit(kit, name, sr, rng, velocity, position):
    k = 2.0 ** (kit.tune / 12.0)
    v = float(np.clip(velocity, 0.0, 1.0))
    if name == "kick":
        y = _kick(kit, sr, rng, v, k, kit.decay, position)
    else:
        y = _tom(kit, name, sr, rng, v, k, kit.decay, position)
    # Match the energy of the attack, allowing peak/RMS to vary per stroke.
    # Scale the window with the decay control for very short notes.
    stop = min(len(y), max(1, round(0.1 * sr * min(1.0, kit.decay))))
    rms = max(1.0e-10, float(np.sqrt(np.mean(y[:stop] ** 2))))
    nominal, slope = LEVEL[name]
    target = nominal * v**slope
    scale = target / rms
    if np.max(abs(y)) * scale <= .85:
        return y * scale

    def limit(x):
        samples = x.copy()
        high = abs(samples) > .85
        z = samples[high]
        samples[high] = np.sign(z)*(.85+.14*np.tanh((abs(z)-.85)/.14))
        return samples

    # A rare tall peak must not reduce the energy of the whole stroke.
    # Iterate on the short window and apply the same gain to the full voice.
    for _ in range(5):
        achieved = np.sqrt(np.mean(limit(y[:stop]*scale)**2))
        if achieved >= .99999*target or achieved < 1.e-10:
            break
        scale *= min(1.5, target/achieved)
    return limit(y*scale)
