"""Neck pickup with a finite sensing region and delayed palm closure.

Fitted numerical controls for P2 of Guitar-TECHS by Hegel Pedroza,
Wallace Abreu, Ryan M. Corey and Iran R. Roman (CC BY 4.0).
https://zenodo.org/records/14963133 . See tools/nickel_audit.py.
"""

from __future__ import annotations

import numpy as np

from notes.engine.articulation import pitch_curve
from notes.engine.coil import STIFFNESS
from notes.engine.coil_palm import _parameter
from notes.engine.dsp import filt, vel_gain
from notes.engine.instruments.strings import _gate

# Six strings from high e to low E in each group. Levels in dB at .75
# velocity. Gain/octave, decay in dB/s and per-string loss coefficients.
# fmt: off
RING=np.array([
    -30.4846782, -30.6290782, -31.3946962, -33.9656292, -30.5885602, -26.5988341,
    -.4525097, 1.8600988, 2.4689890, 4.9205752, 2.9266608, 2.0170162,
    5.0345617, 4.4911038, 5.5856916, 4.7576895, 3.7967749, 5.2172506,
    1.0761197, .6186677, .3464659, .1581766, .1124070, .3018665,
    .2256769, .1731186, 1.0303911, .0345136, .1051835, 6.7865654, 17.9990382, 7.5035337,
    .6558962, 3., 2.2043915, 4.3022382
])
# A separate touch and pick geometry under the palm. Two more groups:
# start of closure in seconds on an open string, then additional dB/s.
MUTE=np.array([
    -24.5445726, -18.0853911, -22.1616031, -20.8700932, -17.0859668, -13.4691334,
    -.8223320, -3.1533421, -.2614421, 1.0053758, 1.3460570, -.9407010,
    10.0255278, 17.0570805, 12.5073044, 6.9596531, 4., 69.6988972,
    .1284749, .1103102, .1277650, .1163706, .0929136, .2885758,
    957.9386894, 547.5721030, 578.0574948, 293.8800712, 210.0720307, 10.,
    .2267098, .1968953, .9881209, .23, .2113313, 7.3686267, 41.4752460, 19.9999977,
    1.2338170, .7950047, 0., .6510897
])
# fmt: on
RING.flags.writeable = False
MUTE.flags.writeable = False

# Fitted roll-off before the shared electrical filter, high e to low E.
RING_CORNERS = (1450.0, 1850.0, 2100.0, 1850.0, 2100.0, 1650.0)
MUTE_CORNERS = (3000.0, 2100.0, 2100.0, 1850.0, 1850.0, 1450.0)
TREBLE_RATES = (6.41, 6.81, 13.68)  # additional dB/s per kHz
TRANSITION = .034
# Initial loss in dB over one gate, when the palm tightens as a
# fraction of the gate, and extra loss in dB per gate. High e to low E.
# Fitted to the pitched part of the P2 mutes, see tools/string_stop_audit.py.
GATE_LOSS = (3.481462, 4.977638, 5.705156, 12.004465, 13.448929, 17.134597)
GATE_START = (.734819, .728597, .756461, .653211, .761357, .381578)
GATE_BRAKE = (125.830495, 75.766296, 75.433823, 53.172443, 52.259456, 13.091762)


def stop_loss(u, delay, rate):
    """Integrated extra loss in dB. Pressure rises over 14% of the gate."""
    after = np.maximum(0., u - delay)
    ramp = np.minimum(.14, after)
    return rate * (after - ramp + ramp*ramp/.28)


def excitation(par, i, h, r, position, pluck):
    """Two geometric combs at the pickup and pick, power averaged over contact width."""
    base, slope = par[:12].reshape(2, 6)[:, i]
    magnet, pick, reach, width, floor, tilt, roll, knee = par[-12:-4]
    u = np.minimum(0.97, (magnet if position is None else position) * r)
    v = np.minimum(0.97, (pick if pluck is None else pluck) * r**reach)
    w = np.exp(-2.0 * (np.pi * v * h * width) ** 2)
    a = np.sin(np.pi * h * u) ** 2 + floor**2
    b = w * np.sin(np.pi * h * v) ** 2 + 0.5 * (1.0 - w) + floor**2
    gain = base + slope * np.log2(r) + 10.0 * np.log10(a * b) - tilt * np.log2(h)
    gain -= roll * np.log10(1 + (h * r / knee) ** 2)
    signs = np.sin(np.pi * h * u) * np.sin(np.pi * h * v)
    return gain, signs


def rates(par, i, h, r, hz, muted):
    """Free vibration and loaded string losses, in dB/s."""
    loss = par[12:18][i]
    if muted:
        k, order, air, _ = par[-4:]
        return loss * r**k * h**order + air * (hz * h / 1500.0) ** 1.5
    k, tension, order, air = par[-4:]
    return loss * r**k + par[18:24][i] * (h - 1.0) ** order * r**tension + air * (hz * h / 1500.0) ** 1.5


def late_rates(i, frequency, loss, amount):
    """Keep the original prompt loss and bound the late rate above 1.2 kHz."""
    if i >= len(TREBLE_RATES) or not amount:
        return loss
    ceiling = 4. + TREBLE_RATES[i]*frequency/1000.
    mix = amount*np.clip((frequency-1200.)/500., 0., 1.)
    return loss + mix*np.minimum(0., ceiling-loss)


def closure(par, i, r, t, close=None):
    """Extra loss in dB from smoothly applying a brake over 25 ms."""
    start = par[18:24][i] * r ** (-par[-1]) if close is None else close
    elapsed = np.maximum(0.0, t - start)
    ramp = np.minimum(0.025, elapsed)
    return par[24:30][i] * (elapsed - ramp + 20 * ramp * ramp)


def _click(n, sr, rng, muted):
    """Brief pick friction. Fixed duration and energy across sample rates."""
    count = min(n, round(0.022 * sr))
    t = np.arange(count) / sr
    x = filt(rng.normal(size=count), "highpass", 650.0, sr)
    x = filt(x, "lowpass", 3100.0, sr)
    amp = 0.013 if muted else 0.0027
    return amp * np.sqrt(sr / 48000.0) * x * np.exp(-t / (0.0036 if muted else 0.0018))


def neck_voice(model, v, ctx, rng, i, scale, pick, hardness, contact):
    params = v.params
    muted = bool(params.get("palm_mute", False))
    legato = bool(params.get("legato", False))
    gate = ctx.samples(v.dur)
    n = gate + ctx.samples(model.release)
    sr = ctx.sr
    if not n:
        return np.zeros(0)
    t = np.arange(n) / sr
    curve = pitch_curve(params, n, sr, vibrato_shape="push", rng=rng)
    if curve is None:
        curve = np.zeros(n)
    if muted:
        pressure = _parameter(params, "palm_pressure", model.palm_pressure, 0.2, 4.0)
        close = None
        if "palm_close" in params:
            close = _parameter(params, "palm_close", 0.0, 0.0, 30.0)
        timing = params.get("palm_timing", model.palm_timing)
        if timing not in ("fret", "gate"):
            raise ValueError("palm_timing must be fret or gate")
        follow = timing == "gate" and close is None
        if follow:
            # Bound extrapolation but leave the score gate and release intact.
            span = min(.8, max(.04, v.dur))
            brake = pressure * stop_loss(t / span, GATE_START[i], GATE_BRAKE[i])
        else:
            brake = pressure * closure(MUTE, i, 1.0 / scale, t, close)
        # A small pitch rise accompanies the increasing load on the
        # plain strings. Do not bend the part before the hand closes.
        motion = (0.13, 0.21, 0.15, 0.05, 0.02, 0.0)[i]
        curve += motion * (1.0 - np.exp(-brake / 14.0))
    else:
        brake = 0.0
    if not legato:
        curve += 0.01 * model.pitch_attack * v.vel * np.exp(-t / 0.047)
    ratio = np.exp2(curve / 12.0)
    if not np.isfinite(ratio).all() or np.any(ratio <= 0):
        raise ValueError("invalid pitch curve")
    phase = np.cumsum(ratio) * (2 * np.pi * v.freq / sr)
    r = 1.0 / scale
    h = np.arange(1.0, 57.0)
    b = _parameter(params, "stiffness", STIFFNESS[i] * r * r, 0.0, 0.01)
    modes = h * np.sqrt((1.0 + b * h * h) / (1.0 + b))
    par = MUTE if muted else RING
    db, signs = excitation(par, i, h, r, model.pickup_position, pick)
    loss = rates(par, i, h, r, v.freq, muted)
    touch = hardness - 0.7 + 0.32 * (v.vel - 0.75) - 0.28 * legato
    change = 0.
    if muted:
        tilt = _parameter(params, "mute_loss_tilt", 0.0, 0.0, 0.95)
        touch += 1.4 * (_parameter(params, "mute_brightness", 0.75, 0.0, 1.0) - 0.75)
        rise = _parameter(params, "mute_rise", 0.0, 0.0, 0.1)
        if "mute_decay" in params:
            seconds = _parameter(params, "mute_decay", 0.5, 0.001, 60.0)
            loss *= (60.0 / seconds) / loss[0]
        elif follow:
            # Move the broadband loss, keeping the relative rates of
            # the individual overtones at this fret intact.
            change = GATE_LOSS[i] / span - loss[0]
            loss += change
        loss *= pressure * (1.0 + tilt * (h - 1.0) ** 0.7)
        change *= pressure
    else:
        rise = 0.0
    prompt = loss
    if not muted:
        loss = late_rates(i, v.freq*h, loss, model.treble_sustain)/model.sustain
        prompt = prompt/model.sustain
    gain = np.copysign(10.0 ** ((db + 5.5 * touch * np.log2(h)) / 20.0), signs)
    y = np.zeros(n)
    for k, m in enumerate(modes):
        freq = v.freq * m
        if freq > 12500.0 or abs(gain[k]) < 1.0e-6:
            continue
        end = min(n, max(1, int(105.0 * sr / loss[k])))
        ceiling = np.clip((0.47 - freq * ratio[:end] / sr) / 0.07, 0.0, 1.0)
        angle = phase[:end] * m + np.pi / 2 + rng.normal(0.0, 0.09)
        wave = np.sin(angle)
        if model.polarization:
            drift = 2.0 ** (rng.uniform(-1.6, 1.6) / 1200.0)
            wave += model.polarization * np.sin(angle * drift + rng.uniform(-np.pi, np.pi))
        exponent = -(0.05 * np.log(10.0)) * loss[k] * t[:end]
        if change:
            # Integrate the 14 ms transition from initial loss to the
            # gate-dependent rate without a step at the pick transient.
            exponent += (.05*np.log(10.))*change*.014*(-np.expm1(-t[:end]/.014))
        if prompt[k] > loss[k]:
            # Integrate an exponentially relaxing loss rate. Preserve the
            # original attack and never introduce an upward gain step.
            area = (prompt[k]-loss[k])*TRANSITION*(-np.expm1(-t[:end]/TRANSITION))
            exponent -= (.05*np.log(10.))*area
        y[:end] += gain[k] * wave * np.exp(exponent) * ceiling
    if not legato and model.pick_noise and contact:
        click = _click(n, sr, rng, muted)
        amp = model.pick_noise / 0.38 * contact * model.attack_colour * (0.23 + 1.1 * hardness)
        y[: len(click)] += amp * click
    if muted and not legato:
        # Brief excess from the loaded pick releasing the string.
        y *= 1.0 + 1.25 * model.attack_colour * np.exp(-t / 0.006)
    if rise:
        count = min(n, ctx.samples(rise))
        y[:count] *= np.sin(np.arange(count) * np.pi / (2 * rise * sr)) ** 2
    amp = (model.level / 0.30) * vel_gain(v.vel) / vel_gain(0.75) * (0.69 if legato else 1.0)
    corner = (MUTE_CORNERS if muted else RING_CORNERS)[i]
    signal = filt(y * 10.0 ** (-brake / 20.0), "lowpass", corner, sr, 0.71)
    return amp * signal * _gate(gate, n, sr, model.release)
