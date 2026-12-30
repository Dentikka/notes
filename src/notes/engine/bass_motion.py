"""Motion of a plucked or struck wound bass string, up to the DI preamp."""

import numpy as np

from notes.engine import bass_response as model
from notes.engine.bass import OPEN, STIFFNESS_SCALE, STYLES
from notes.engine.bass_contact import CONTACTS, impact, launch, palm_attack, palm_limit, palm_loss
from notes.engine.dsp import filt
from notes.engine.hammer import _block_mode

_POSITION = (1, 1.7, 2.4, 3, 3.7, 4.35, 5, 5.6, 6.4, 7.5, 9, 11, 14, 18, 23, 31, 46, 64)
_ORDER = (1, 2, 3, 4, 5, 6, 8, 11, 16, 24, 36, 48)
_LOSS = (1, 2, 4, 8, 13, 20, 32, 53)
_DB = np.log(10.0) / 20
_T0 = 0.16
_PROMPT = 0.083


def stop_envelope(t, mode):
    """Relative pressure after key-off, measured on IDMT-SMT-Bass isolated plucks."""
    # Contact builds over the first few ms. A second slower decay remains
    # after the initial loss, strongest on thumb slaps and popped strings.
    attack, residual, share = {
        "finger": (480., 155., .105),
        "thumb": (490., 92., .105),
        "pick": (325., 80., .155),
        "pop": (355., 85., .14),
    }[mode]
    exposure = t + .006*np.expm1(-t/.006)
    level = (1.-share)*np.exp(-_DB*attack*exposure) + share*np.exp(-_DB*residual*exposure)
    fade = np.clip((.20-t)/.04, 0., 1.)
    return level*fade*fade*(3.-2.*fade)


def _curve(x, knots, values):
    return np.interp(np.log(x), np.log(knots), values)


def _response(h, freq, ratio, w, m, pickup, contact):
    """Pressure, sign of bridge velocity and loss in two time regimes.

    Use true length for the moving combs, but stop extrapolating empirical
    log-amplitude slopes beyond the first octave of the fretboard.
    """
    x = h / ratio
    u = min(-np.log2(ratio), 1.0) - 0.5
    f = freq * h
    a = np.sin(np.pi * pickup * x)
    b = np.cos(np.pi * 0.047 * x)
    c = np.sin(np.pi * contact * x)
    width = (0.031, 0.02, 0.075, 0.028, 0.03)[m]
    spread = np.exp(-2.0 * np.square(np.pi * width * x))
    # Imperfect cancellation from finite contact and aperture.
    comb = (a * a + 0.04) * (b * b + 0.04) * (0.54 + spread * (c * c - 0.5))
    db = (
        3.2 * np.log10(comb)
        + _curve(x, _POSITION, model.SPACING)
        + _curve(h, _ORDER, model.ORDER + model.GESTURE[m])
        + model.WIRE[0, w]
        + model.WIRE[1, w] * u
        + model.WIRE[2, w] * np.minimum(h - 1.0, 5.0) / 5.0
        + model.COUPLING[m, w]
        + u * (model.SHIFT[0, m] + model.SHIFT[1, m] * np.log2(h))
        + _curve(f, np.geomspace(40.0, 7000.0, 13), model.RESPONSE)
        + _curve(h, (1, 2, 3, 4, 6, 10, 16), model.GAUGE[w])
        + _curve(x, (1, 2, 3, 4, 5, 6, 7, 9, 12, 16), model.POSITION[m])
        + _curve(h, (1, 2, 3, 5, 9), model.CONTACT[m * 4 + w])
    )
    speed = np.minimum(f / 2200.0, 3.0)
    slow = (
        _curve(h, _LOSS, model.TAIL[m])
        + model.LENGTH[0, w]
        + 2 * u * model.LENGTH[1, w]
        + model.LOSS[0] * speed
        + _curve(f, (140, 320, 620, 1200, 2400, 4800), model.LOSS[1:])
    )
    fast = _curve(h, _LOSS, model.PROMPT[m]) + model.ATTACK[w] + model.ATTACK[4] * speed
    return db, np.copysign(1.0, a * b * c), np.clip(slow, 2.0, 90.0), np.clip(fast, -3.0, 16.0)


def _lifetime(rate, scales):
    if not scales:
        return rate
    adjusted = rate.copy()
    k = min(len(rate), len(scales))
    adjusted[:k] /= scales[:k]
    return adjusted


def motion(n, sr, rng, bass, v, mode, ratio, stiffness, pickup, contact, losses, secondary):
    """Two polarizations share the excitation. Each can ring independently."""
    string = v.params.get("string")
    w = string - 1 if string is not None else next((i for i, k in enumerate(OPEN) if v.pitch >= k), 3)
    m = tuple(STYLES).index(mode)
    if "stiffness" not in v.params:
        if bass.open_stiffness:
            stiffness = bass.open_stiffness[w] / ratio**2
        else:
            stiffness *= STIFFNESS_SCALE[w]
    h = np.arange(1.0, 61.0)
    f = v.freq * h * np.sqrt((1.0 + stiffness * h * h) / (1.0 + stiffness))
    keep = f < min(0.44 * sr, 7500.0)
    h, f = h[keep], f[keep]
    if not len(h):
        return np.zeros(n)
    strength = v.vel - 0.7
    contact = min(0.96 * ratio, contact * np.exp(rng.normal(0.0, 0.026)))
    db, sign, slow, fast = _response(h, v.freq, ratio, w, m, pickup, contact)
    if mode == "mute":
        # Palm contact couples the higher modes much more strongly. A single
        # broadband loss fitted from all partials over-damps the two low strings.
        slow[0] = (14.0, 16.0, 11.0, 11.0)[w]
        fast[0] = (6.0, 3.8, 2.0, 1.4)[w]
        fast[1:] = np.minimum(fast[1:], 7.0)
        db -= np.minimum(7.0, np.maximum(0.0, (h - 1.0) * 1.7))
    else:
        slow[:3] = 0.4 * slow[:3] + 0.6 * (4.4, 4.7, 4.7, 5.4)[w]
        lift_db = (0.0, 2.7, 0.0, 2.8, 3.8)[m]
        db += lift_db * np.clip(np.log2(f / 285.0), 0.0, 1.4)
    # Weak partials near the measurement floor have little support.
    db -= 14 * np.maximum(0.0, np.log2(h / 21.0)) + 14 * np.maximum(0.0, np.log2(f / 2600.0))
    if bass.bass_model == "roundwound" and mode != "mute":
        # A low action lets the moving string repeatedly graze the frets.
        # The narrow-contact response is bright even after the initial snap.
        edge = np.interp(v.vel, (0.0, 0.35, 0.62, 0.85, 1.0), (0.0, 0.14, 0.6, 0.87, 1.0))
        bright = _curve(
            h, (1, 2, 3, 4, 5, 7, 10, 16, 24, 40, 60), (-5, -4, -15, -20, -28, -19, -24, -27, -34, -42, -51)
        )
        bright += edge * np.clip(3.4 * np.log2(h) - 1.0, -2.0, 11.0)
        db = 0.22 * db + 0.78 * bright
        db[h == 2] -= 1.6 + 1.6 * edge
        slow = (4.0 + 2.0 * edge) + np.minimum(45.0, f * 0.006)
        fast = np.minimum(10.0, 0.4 + 5.0 * edge + f * 0.001)
    db += (bass.brightness - 0.5) * 5.0 * np.log2(h) + strength * 2.0 * np.log2(h)
    if bass.bass_profile:
        db[:10] += bass.bass_profile[m][: min(10, len(h))]
    for row in bass.string_voicing:
        if row[:2] == (mode, w+1):
            db[:10] += row[2:2+min(10, len(h))]
            break
    db += rng.normal(0.0, 1.15, len(h))
    gain = np.exp(_DB * db)
    gain /= max(np.linalg.norm(gain), 1.0e-10)
    lift = np.minimum(9.0, slow * _T0) - fast * np.exp(-_T0 / _PROMPT)
    stroke = CONTACTS[mode] if bass.strike_model == "travel" and not v.params.get("legato") else None
    if stroke:
        angle, excess, relax = launch(mode, f, v.freq, ratio, contact, pickup, h, rng)
    else:
        angle = rng.normal(-1.5, 0.38, len(h))
    state = sign * gain * np.exp(_DB * lift + 1j * angle)
    weight = np.clip((f - 200.0) / 3400.0, 0.0, 1.0)
    rate = slow * ((1.0 - weight) * 10.5 / bass.sustain + weight * 0.36 / bass.treble_decay)
    primary = _lifetime(rate, losses)
    partner = _lifetime(rate, (*secondary, *losses[len(secondary) :]))
    part = bass.polarization
    detune = np.exp2(rng.uniform(0.9, 3.8) / 1200.0)
    phase = np.exp(1j * rng.uniform(-1.4, 1.4))
    t = np.arange(n) / sr
    prompt = np.exp(-t / _PROMPT)
    position = (w+1, v.pitch-OPEN[w])
    rates = next((r[2:] for r in bass.fret_losses if r[:2] == position), ()) if mode != "mute" else ()
    if rates:
        elapsed = np.clip(t-.16, 0., 1.04)
    attack = bass.palm_attack if stroke and mode == "mute" and w > 0 else 0.
    if attack:
        direct, weights, fade = palm_attack(t, w, attack, gain, lift, slow, fast, excess, relax, _PROMPT)
    if stroke:
        front = np.exp(-t / relax)
    y = np.zeros(n)
    for k, omega in enumerate(2.0 * np.pi * f):
        wave = _block_mode(n, sr, 0.0, omega, state[k], 60.0 / primary[k])
        if part:
            wave += _block_mode(n, sr, 0.0, omega * detune, part * phase * state[k], 67.0 / partner[k])
        exponent = _DB * fast[k] * prompt
        if k < len(rates):
            # Keep both polarizations decaying even with long sustain overrides.
            slowest = min(primary[k], partner[k]*60./67.) if part else primary[k]
            exponent -= _DB * max(rates[k], -.85*slowest) * elapsed
        if stroke:
            exponent += _DB * excess[k] * front
        if k == 0 and mode == "mute" and bass.palm_response:
            exponent += _DB * palm_loss(t, w, ratio, bass.palm_response, primary[k], partner[k])
        if attack and weights[k]:
            exponent += _DB * weights[k] * fade
        y += wave * np.exp(exponent)
    rise = stroke.rise if stroke else (0.0025, 0.012, 0.003 + 0.001 * w, 0.0015, 0.0025)[m]
    if stroke and mode == "mute":
        y *= palm_limit(t, gain, lift, slow, fast, excess, relax, _PROMPT)
        if attack:
            y *= np.exp(_DB * direct)
    if bass.bass_model == "roundwound":
        rise *= 0.24
        if mode != "mute" and not v.params.get("legato"):
            y *= 1.0 + 1.05 * v.vel**8 * np.exp(-t / 0.016)
    return y * (1.0 - np.exp(-t / rise)) / (1.0 + 0.7 * part)


def collision(y, sr, rng, v, mode, clank, *, ratio=None):
    """Low knock followed by fret noise as the string rebounds."""
    if not clank:
        return
    m = tuple(STYLES).index(mode)
    strength = (clank / 0.3) * (v.vel / 0.7) ** 1.6 * np.exp(rng.normal(0.0, 0.14))
    travel = ratio is not None
    if travel:
        start, knock = impact(mode, v.freq, ratio)
    else:
        start = (0.002, 0.009, 0.002, 0.006, 0.012)[m]
    start *= rng.uniform(0.86, 1.13)
    for j in range(7):
        offset = round(sr * (start + j * 0.5 / v.freq))
        count = min(len(y) - offset, round(sr * 0.065))
        if count <= 1:
            break
        t = np.arange(count) / sr
        center = (1150, 2500, 670, 3100, 3300)[m]
        noise = filt(rng.standard_normal(count), "bandpass", min(center, 0.39 * sr), sr, 0.86)
        burst = (0.009, 0.038, 0.025, 0.27, 0.39)[m] * noise * np.exp(-t / (0.009, 0.013, 0.008, 0.015, 0.022)[m])
        if travel and mode == "pop":
            burst *= 0.82 * np.exp(t * 11.0)
        elif travel and mode == "mute":
            burst *= 1.45
        if m == 2 and j == 0:
            burst += 0.082 * np.sin(2 * np.pi * rng.uniform(550, 750) * t) * np.exp(-t / 0.011)
        if m == 1:
            burst += 0.14 * filt(rng.standard_normal(count), "bandpass", 820, sr, 2.0) * np.exp(-t / 0.014)
        if not j and m >= 3:
            freq = knock * rng.uniform(0.96, 1.04) if travel else (205 if m == 3 else 170) * rng.uniform(0.9, 1.1)
            burst += (5.6 if m == 3 else 3.8) * np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.007)
        hit = (1.0 - np.exp(-t / 0.00048)) * np.minimum(1.0, (count - 1 - np.arange(count)) / (0.003 * sr))
        y[offset : offset + count] += strength * ((0.63, 0.69, 0.38, 0.72, 0.78)[m] ** j) * burst * hit


def rattle(y, sr, rng, v, clank):
    """Intermittent buzz follows the excursions of the bent string."""
    n = min(len(y), round(sr * 0.85))
    if n < 2 or not clank:
        return
    t = np.arange(n) / sr
    # Line contact at the next fret and a cluster of ringing metal modes.
    force = np.interp(v.vel, (0.0, 0.35, 0.62, 0.85, 1.0), (0.0, 0.054, 0.33, 0.88, 2.25))
    force *= clank / 0.3 * np.exp(rng.normal(0.0, 0.16))
    motion = filt(y[:n], "lowpass", min(450.0, v.freq * 3.2), sr, 0.77)
    contact = np.square(np.maximum(0.0, np.tanh(2.4 * motion) - 0.18))
    pulse = 1.0 - np.exp(-t / 0.001)
    density = (0.27 + 1.85 * contact) * pulse
    ring = np.zeros(n)
    for center, q in ((1050.0, 2.2), (2300.0, 2.5), (3650.0, 1.4)):
        ring += filt(
            density * rng.standard_normal(n), "bandpass", min(0.39 * sr, center * rng.uniform(0.9, 1.1)), sr, q
        )
    envelope = force * (1.9 * np.exp(-t / 0.019) + 1.3 * np.exp(-t / 0.116)) * (1.0 - np.exp(-t / 0.008))
    y[:n] += ring * envelope * np.minimum(1.0, (n - 1 - np.arange(n)) / (0.006 * sr))


def compressed_touch(velocity):
    """Excursion saturates while the contact energy continues to rise."""
    return np.interp(velocity, (0.0, 0.12, 0.35, 0.62, 0.85, 1.0), (0.0, 0.08, 0.34, 0.53, 0.58, 0.61))
