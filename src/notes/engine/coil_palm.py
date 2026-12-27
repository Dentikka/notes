"""Modal palm damping for an electric string, before the shared pickup and drive.

Numerical fit to isolated P1 palm mutes, Guitar-TECHS by Hegel Pedroza,
Wallace Abreu, Ryan M. Corey and Iran R. Roman, CC BY 4.0.
https://zenodo.org/records/14963133 . See tools/coil_palm_audit.py.
"""
from __future__ import annotations

import numpy as np

from notes.engine.articulation import pitch_curve
from notes.engine.coil import STIFFNESS
from notes.engine.dsp import filt, vel_gain
from notes.engine.instruments.strings import _gate

# High e to low E. Open fundamental dB, gain/octave, loss in dB/s, loss
# exponent, spectral tilt dB/octave, high-mode knee, then shared geometry.
COEFFICIENTS = np.array([
    -36.6582659, -35.0939155, -38.1620725, -37.1194667, -36.3821868, -37.6407344,
    11.6655306, 11.1006613, 11.5287859, 10.1877721, 10.6894434, 10.6812741,
    80.8479151, 91.2259082, 37.5967667, 33.8024494, 26.6058552, 7.0646430,
    2.1547082, 1.6517571, 1.7231847, 2.3035318, 2.5083463, 3.1389682,
    2.4714467, 2.8910200, 2.5886062, 2., 2., 2.,
    4.6501047, 4.2065918, 3.6493759, 2.4726949, 1.6652400, 2.9540631,
    .1658154, .0654562, .0252328, 1.5551783, 1233.4131727, 20.3416520,
])
COEFFICIENTS.flags.writeable = False

# Modal knee in Hz, friction level at 48 kHz, high/low corners and decay
# time in ms. Rounded estimates from the two first windows of the same
# 60 plucks. These describe the bridge signal before the shared pickup.
FRICTION = (
    (3257., -29.9, 2200., 3373., 5.80),
    (3437., -32.3, 60., 3244., 5.76),
    (2366., -17.9, 1457., 1718., 4.67),
    (1150., -17.1, 188., 1631., 4.61),
    (2467., -17., 243., 1287., 5.83),
    (1600., -17., 77., 900., 5.87),
)


def palm_modes(p, i, h, r, *, position=None, pluck=None):
    """Amplitude (dB) and loss (dB/s). r is open length over speaking length."""
    base, shift, rate, k, tilt, cut = p[:36].reshape(6, 6)[:, i]
    pick, magnet, width, order, limit, roll = p[36:]
    u = magnet*r if position is None else np.minimum(.965, position*r)
    v = pick*r**.9 if pluck is None else np.minimum(.94, pluck*r**.9)

    def power(n):
        w = np.exp(-2.*(np.pi*n*width*r)**2)
        return (.1**2+np.sin(np.pi*n*u)**2)*(.02+(1-w)*.5+w*np.sin(np.pi*n*v)**2)

    # Spread of contact locations smooths the nodes. Do not divide by
    # a vanishing fundamental when a custom pickup or pluck moves to a node.
    gain = 10*np.log10(power(h)/power(1.))
    if position is not None or pluck is not None:
        gain = np.minimum(gain, 12.)
    level = base+shift*np.log2(r)+gain-tilt*np.log2(h)
    level -= roll*np.log10((1.+(h*r/cut)**2)/(1.+(r/cut)**2))
    # A shorter speaking length puts the palm farther into the anti-node.
    loss = rate*r**k*h**order
    return level, loss/(1.+loss/limit)


def _parameter(params, key, default, low, high):
    x = params.get(key, default)
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f'{key} must be numeric')
    if not np.isfinite(x) or not low <= x <= high:
        raise ValueError(f'{key} must be finite in [{low}, {high}]')
    return float(x)


def palm_voice(model, voice, ctx, rng, index, scale, pick, hardness, contact, *, friction=None):
    """Damped, coupled-to-hand response. No IR, sample or measured phase."""
    params = voice.params
    pressure = _parameter(params, 'palm_pressure', model.palm_pressure, .2, 4.)
    tilt = _parameter(params, 'mute_loss_tilt', 0., 0., .95)
    rise = _parameter(params, 'mute_rise', 0., 0., .1)
    bright = _parameter(params, 'mute_brightness', .75, 0., 1.)
    b = _parameter(params, 'stiffness', STIFFNESS[index]/scale**2, 0., .01)
    sr = ctx.sr
    gate = ctx.samples(voice.dur)
    n = gate+ctx.samples(model.release)
    if not n:
        return np.zeros(0)
    t = np.arange(n)/sr
    legato = bool(params.get('legato', False))
    curve = pitch_curve(params, n, sr, vibrato_shape='push', rng=rng)
    if curve is None:
        curve = np.zeros(n)
    if not legato:
        curve += .01*model.pitch_attack*voice.vel*np.exp(-t/.036)
    ratio = np.exp2(curve/12.)
    if not np.isfinite(ratio).all() or np.any(ratio <= 0):
        raise ValueError('invalid pitch curve')
    phase = np.cumsum(ratio)*(2*np.pi*voice.freq/sr)

    h = np.arange(1., 57.)
    modes = h*np.sqrt((1.+b*h*h)/(1.+b))
    r = 1./scale
    position = model.pickup_position
    if position is None:
        position = {'bridge': None, 'middle': .15, 'neck': .24}[model.pickup]
    level, loss = palm_modes(COEFFICIENTS, index, h, r, position=position, pluck=pick)
    if 'mute_decay' in params:
        seconds = _parameter(params, 'mute_decay', .5, .001, 60.)
        loss *= (60./seconds)/loss[0]
    loss *= pressure*(1.+tilt*(h-1.)**.7)
    touch = hardness-.7+.32*(voice.vel-.75)+1.4*(bright-.75)-.28*legato
    level += 5.5*touch*np.log2(h)
    magnet = position or COEFFICIENTS[37]
    point = pick or COEFFICIENTS[36]
    signs = np.sin(np.pi*h*min(.965, magnet*r))*np.sin(np.pi*h*min(.94, point*r**.9))
    gain = np.copysign(10.**(level/20.), signs)
    knee, noise_db, bottom, top, tau_ms = FRICTION[index] if friction is None else friction
    gain /= np.sqrt(1.+(voice.freq*modes/knee)**8)
    y = np.zeros(n)
    for k, m in enumerate(modes):
        freq = voice.freq*m
        if freq > 12500. or abs(gain[k]) < 1e-6:
            continue
        # The upper modes usually expire during the first few cycles.
        stop = min(n, max(1, int(105.*sr/loss[k])))
        ceiling = np.clip((.47-freq*ratio[:stop]/sr)/.07, 0., 1.)
        # Velocity at the pickup is in quadrature with displacement.
        theta = phase[:stop]*m+np.pi/2+rng.normal(0., .1)
        wave = np.sin(theta)
        if model.polarization:
            detune = 2.**(rng.uniform(-1.6, 1.6)/1200.)
            wave += model.polarization*np.sin(theta*detune+rng.uniform(-np.pi, np.pi))
        y[:stop] += wave*gain[k]*np.exp(-(.05*np.log(10.))*loss[k]*t[:stop])*ceiling

    if not legato and model.pick_noise and contact:
        # Short pick friction, with less high end through the bass windings.
        length = min(n, ctx.samples(.045))
        if length:
            noise = filt(rng.normal(size=length), 'highpass', bottom, sr, .71)
            for _ in range(2):
                noise = filt(noise, 'lowpass', top, sr)
            strength = 10.**(.05*noise_db)*np.sqrt(sr/48000.)
            amp = strength*model.pick_noise/.38*contact*model.attack_colour*(.23+1.1*hardness)*r**.25
            y[:length] += noise*amp*np.exp(-t[:length]*(1000./tau_ms))
    if rise:
        count = min(n, ctx.samples(rise))
        y[:count] *= np.sin(np.arange(count)*np.pi/(2*rise*sr))**2
    # P1 is calibrated at .75 velocity. The standard coil has the higher
    # nominal DI level used by the unmuted single-coil instrument.
    amp = (1. if model.voicing == 'flatwound' else 5.)*(.69 if legato else 1.)
    amp *= (model.level/.30)*vel_gain(voice.vel)/vel_gain(.75)
    return amp*y*_gate(gate, n, sr, model.release)
