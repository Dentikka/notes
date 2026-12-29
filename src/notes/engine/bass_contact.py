"""Travelling wave launch on a wound bass string.

Distances are fractions of open length. An initial disturbance passes the
pickup, reflects at the bridge and passes the pickup a second time with
opposite polarity. Both passes belong to a single pitched oscillator bank.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Release:
    travel: float  # scale of the wave pair's centre of travel
    delay: float  # contact compliance (seconds)
    scatter: float  # radians of phase scatter
    rise: float  # time constant of the release
    softness: float  # early attenuation in dB per octave
    collision: float  # onset of rattling (seconds)


CONTACTS = {
    "finger": Release(1.18, 0.00315, 0.094, 0.0031, 0.62, 0.002),
    "pick": Release(1.05, 0.0032, 0.121, 0.0085, 0.42, 0.007),
    "mute": Release(1.72, 0.0035, 0.12, 0.0055, 0.0, 0.002),
    "thumb": Release(0.32, 0.0003, 0.53, 0.0025, 1.14, 0.00245),
    "pop": Release(1.15, 0.0032, 0.27, 0.005, 0.19, 0.003),
}


def launch(mode, f, freq, ratio, contact, pickup, h, rng):
    style = CONTACTS[mode]
    # Direct and reflected path lengths are |x-p| and x+p. Their mean
    # is max(x,p). Bound the estimate outside the fitted picking region.
    transit = min(max(pickup, contact), 0.25) / (2.0 * freq * ratio)
    delay = style.delay + style.travel * transit
    angle = rng.normal(-np.pi / 2, style.scatter, len(h)) - (2.0 * np.pi * delay) * f
    if mode == "mute":
        # A soft stop dissipates the bright modes much earlier than the
        # fundamental. Reconstruct their short initial excess at release.
        fret = np.clip(-np.log2(ratio), 0.0, 1.0)
        low = np.clip(np.log2(98.0 / (freq * ratio)), 0.0, 1.4)
        excess = np.interp(
            h,
            (1.0, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, 16.0),
            (
                -2.0,
                -4.0 + 11.0 * fret - 1.6 * low,
                3.0 + 15.0 * fret - 3.0 * low,
                9.0 + 11.0 * fret - 2.0 * low,
                15.0 + 6.0 * fret,
                18.0,
                12.0,
                0.0,
            ),
        )
        excess -= 7.0 * np.clip(np.log2(f / 560.0), 0.0, 1.0)
        return angle, excess, 0.054
    excess = -style.softness * np.minimum(4.0, np.log2(h))
    return angle, excess, 0.07


def impact(mode, frequency, ratio):
    """Return contact time and centre frequency of the low knock.

    The thumb temporarily stops a short segment of the string near the
    fingerboard. Its effective length depends weakly on the fret. Pulling
    the string away instead gives a tension kick over the fretted span.
    """
    start = CONTACTS[mode].collision
    if mode == "thumb":
        return start + 0.20 / (frequency * ratio * 3.8), frequency * ratio * (3.52 + 1.03 * (1.0 - ratio))
    if mode == "pop":
        return start + min(0.009, 0.345 / frequency), 1.14 * frequency
    return start, 0.0


def palm_loss(t, wire, ratio, amount, primary, partner):
    """Fundamental loss after a palm-muted strike, as an extra dB envelope.

    The correction follows the stopped length on each string. Fit on 107
    IDMT-SMT-Bass notes, ordered G to E. Beyond fret 12 hold the last rate.
    """
    rates = ((-4.30, 3.51, 10., 5.52), (-5., -1.18, 4.87, 10.),
             (-1.76, -2.01, 1.13, 6.91), (-.56, -.28, 2.33, 1.95))
    delta = np.interp(-12.*np.log2(ratio), (0., 5., 8., 12.), rates[wire])
    # Keep both polarizations decaying even with custom modal lifetimes.
    slowest = min(primary, partner*60./67.)
    delta = max(-.5*slowest, amount*delta)
    elapsed = np.maximum(0., t-.10)
    elapsed += .07*np.expm1(-elapsed/.07)
    return np.minimum(18., -delta*elapsed)


def palm_attack(t, wire, amount, gain, lift, loss, prompt, excess, relax, prompt_tau):
    """Relative contact level and brief upper-mode lift on a muted string.

    Preserve the modeled modal power while redistributing energy to
    H2–H8. The lowest string also has a softer initial contact.
    """
    level = -2.4*amount if wire == 3 else 0.
    weights = np.interp(np.arange(1, len(gain)+1), (1, 2, 4, 6, 9), (0., .35, .9, 1., 0.))
    weights *= amount * (0., 4., 3., 3.)[wire]
    times = np.linspace(0., .295, 60)
    u = np.clip((times-.085)/.21, 0., 1.)
    fade = 1.-u*u*(3.-2.*u)
    clock = times[:, None]
    db = lift - loss*clock + prompt*np.exp(-clock/prompt_tau) + excess*np.exp(-clock/relax)
    power = gain**2 * 10.**(db/10.)
    shifted = power * 10.**(fade[:, None]*weights/10.)
    direct = 10.*np.log10(power.sum(1)/shifted.sum(1)) + level*np.exp(-times/.052)*fade
    return np.interp(t, times, direct), weights, np.interp(t, times, fade)


def palm_limit(t, gain, lift, loss, prompt, excess, relax, prompt_tau):
    """Keep transient energy finite when the palm excites many modes.

    Estimate energy from the oscillator bank, before phases or collisions.
    Use a shared envelope to leave relative levels and interference intact.
    """
    times = np.array([0.0, 0.008, 0.016, 0.028, 0.043, 0.063, 0.085, 0.12, 0.16])
    levels = (
        lift
        - loss * times[:, None]
        + prompt * np.exp(-times[:, None] / prompt_tau)
        + excess * np.exp(-times[:, None] / relax)
    )
    energy = np.maximum(1.0e-20, (10.0 ** (levels / 10.0)) @ (gain**2))
    target = np.array([6.7, 6.6, 6.3, 5.6, 4.7, 3.8, 2.9, 1.6, 0.0])
    adjust = np.clip(target - 10 * np.log10(energy / energy[-1]), -16.0, 3.0)
    return 10.0 ** (np.interp(t, times, adjust) / 20.0)
