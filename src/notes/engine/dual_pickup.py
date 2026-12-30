"""Two active pickup sites and a moving pick on a fretted electric string.

Effective modal parameters fitted to 42 isolated EG-IPT direct signals.
Marco Fiorini, Nicolas Brochec, Joakim Borg and Riccardo Pasini, CC BY 4.0.
https://zenodo.org/records/15205644
No measured phases, waveform or individual note tables.
"""

import numpy as np

# Geometry, spectral slope and loss, then six string-specific tilts and decay offsets.
PARAMETERS = (
    0.130803,
    0.147974,
    0.436476,
    0.1935,
    0.945203,
    0.133834,
    0.009913,
    0.171276,
    4.327229,
    4.461598,
    1600,
    -1.40428,
    -0.963438,
    -1.511686,
    8.814939,
    0.506584,
    2.187133,
    0.2,
    -0.594067,
    4,
    -1.37886,
    -0.673552,
    -0.306497,
    1.25009,
    1.092884,
    0.541471,
    2.617147,
    2.387603,
    1.705192,
    -2.452109,
    -1.935808,
    -0.111256,
)


# Site, aperture, floor, tilt, high-frequency compensation and pick geometry.
# "standard" uses 79 EG-IPT picked notes. The other effective responses use
# IDMT-SMT-GUITAR dataset1 neck DI, frets 0/4/8/12 (24 notes per instrument).
# Reduce the upper shelf using the 1.2-5 kHz residual on frets 2/6/10.
# https://zenodo.org/records/7544110 — Fraunhofer IDMT
NECK_PROFILES = {
    "standard": (.2081, .23, .412, -.276, 3.34, PARAMETERS[3], PARAMETERS[4], PARAMETERS[6]),
    "single": (.24339, .19656, .10249, .89688, 7.35, .17863, 1.01918, .01717),
    "humbucker": (.20538, .28012, .28619, .45708, 6.0, .16247, .886, .03190),
}

# Same parameter order, IDMT-SMT-GUITAR Ibanez bridge humbucker.
# Estimated on the open strings and frets 4, 8 and 12 only.
BRIDGE_PROFILE = (.07112, .25958, .24482, .55402, 6.1589, .16127, 1.24197, .02801)


def envelope(p, wire, h, r, freq, position=None, pick=None, *, neck_only=False, neck_profile="standard",
             bridge_only=False):
    """Two finite sensing regions and a pluck that follows part of the fret shift."""
    center, spacing, balance, point, follow, aperture, spread, floor = p[:8]
    if position is not None:
        center = position
    near = np.clip((center - spacing / 2) * r, 0.01, 0.96)
    far = np.clip((center + spacing / 2) * r, 0.01, 0.96)
    magnet = (1 - balance) * np.sin(np.pi * h * near) + balance * np.sin(np.pi * h * far)
    if neck_only or bridge_only:
        profile = BRIDGE_PROFILE if bridge_only else NECK_PROFILES[neck_profile]
        site, aperture, floor, tilt, air, point, follow, spread = profile
        if position is not None:
            site = position
        magnet = np.sin(np.pi * h * np.clip(site * r, .01, .96))
    if pick is not None:
        point = pick
    x = h * r
    sensing = (magnet**2 + floor**2) / (1 + (aperture * x) ** 4)
    finger = h * r**follow
    contact = np.sin(np.pi * h * np.minimum(0.96, point * r**follow))
    blur = np.exp(-2 * (np.pi * spread * finger) ** 2)
    power = sensing * (blur * contact**2 + 0.5 * (1 - blur))
    hz = h * freq
    body, high, roll, third, fourth, second, base, order, scale, losses, transient, edge = p[8:20]
    level = 10 * np.log10(np.maximum(power, 1.0e-12)) - body * np.log2(h)
    level -= high * np.log10(1 + (hz / roll) ** 4)
    level += third * (h == 3) + fourth * (h == 4) + second * (h == 2)
    level += np.asarray(p[20:26])[wire] * np.log2(h)
    if neck_only or bridge_only:
        # Bound extrapolation beyond the harmonics used in the fit.
        level += air * np.log2(1. + (np.minimum(hz, 4000.) / 1500.)**2) + tilt * np.log2(h)
    slope = np.maximum(
        2.0, base + np.asarray(p[26:32])[wire] + order * (h - 1) ** 1.35 * r**scale + losses * (hz / 1200.0) ** 1.25
    )
    lift = transient * np.log2(h) + edge * np.log2(1.0 + hz / 1600.0)
    return level, slope, lift, magnet * contact


# Relative to the wide-pick stiffness after its motion correction. Estimated
# from strong partials 2-5, with a shared prior across all six strings.
DISPERSION = (0.545, 0.419, 1.074, 0.607, 0.682, 0.791)


def settled_loss(wire, h, ratio, *, wound_loss=0.):
    """Late loss in dB/s. Shorter lengths dissipate energy more rapidly.

    The fundamental and higher modes have different length dependence.
    Fit to 0.12-2.9 s of the same EG-IPT notes as the pickup geometry.
    """
    r = np.clip(ratio, 1., 4.)
    base = (2.733, 2.287, 2.922, 1.611, 1.188, 1.086)[wire]
    exponent, excess = (1.788, 2.960) if wire < 3 else (1.702, 1.152)
    higher = excess * (h - 1.)**.671 * r**1.929
    if wire >= 3 and wound_loss:
        # Fit on 21 wound-string notes. Leave the fundamental alone:
        # a common body resonance did not transfer across frets.
        wound = 1.029 * (h - 1.)**1.011 * r**2.129
        higher = higher + wound_loss * (wound - higher)
    return base * r**exponent + higher


# Residual losses (dB/s) at 500 Hz intervals from 500 to 5000 Hz.
# Open B string and change per octave of shortening. Robust fit to
# changes in partial levels relative to the 30-130 ms window.
_B_LOSS = (
    (-.2, 5.9, -6.1, 12.8, 1.2, .7, -3.7, -.9, -.8, -.4),
    (-.2, 1., -1.7, 6.1, -8.4, -4.9, -5.9, -2., -1., -.4),
)


def b_string_loss(hz, ratio, initial, settled):
    base, shift = np.asarray(_B_LOSS)
    rates = base + shift * np.clip(np.log2(ratio), 0., 1.75)
    delta = np.interp(hz, np.arange(12) * 500., np.r_[0., rates, 0.])
    # Keep both early and settled losses positive, even high on the neck.
    delta = np.maximum(delta, -.85 * np.minimum(initial, settled))
    delta[0] = 0.
    return delta


def b_string_clock(t):
    """Integrate a smooth rate ramp and stop accumulating beyond the fit interval."""
    def ramp(x):
        u = np.clip(x, 0., .04)
        return u*u/.08 + np.maximum(x-.04, 0.)
    return ramp(t-.06) - ramp(t-.88)


def loss_clock(t):
    """Integrated transition from initial to settled loss; no jump in slope."""
    u = np.maximum(0., t - .30)
    return u + .52 * np.expm1(-u / .52)


def upper_balance(gain, wire, pitch, hardness, amount):
    """Broad partial deficits on EG-IPT HB-couple at high stopped positions.

    Apply after left-hand excitation, before the pickup load. Avoid
    filling comb zeros or boosting broadband scrape with the harmonics.
    """
    depth = amount*np.interp(pitch, (64., 70., 77.), (0., .72, 1.))
    depth *= np.interp(hardness, (.45, .70, 1.), (1., .48, 0.))
    if not depth:
        return gain
    curve = ((3., 2.5, 3., 4., 3., 2.), (3., 4., 3.5, 4., 3., 2.))[wire]
    out = gain.copy()
    out[1:7] *= 10.**(depth*np.asarray(curve)/20.)
    return out*(np.linalg.norm(gain)/max(np.linalg.norm(out), 1.e-12))


_PLAIN_LOSS = ((1., 5., 5., 2., 2., 5.),
               (2., .5, 5., 6., 1., 1.),
               (2., 9., 5., 7., 6., 6.))


def fret_colour(wire, gain, descending, amount):
    """Relative excitation on linked top strings, from EG-IPT HB-couple.

    The departing finger brushes the string on a pull-off, whereas
    hammer-ons have much less upper-mode excitation. Preserve pickup
    nulls and leave the velocity target to Stop.arrive.
    """
    if descending:
        lift = ((0., .5, 1., 4., 6., 8.),
                (0., 4., 1., 4., 3., 1.),
                (0., 1., 3., 6., 3., 4.))[wire]
    else:
        lift = ((0., 1.5, 0., 0., 0., 0.),
                (0., .5, 0., 3., 2., 0.),
                (0., 2., -1., 3., -2., 1.))[wire]
    out = gain.copy()
    out[:6] *= 10.**(amount*np.asarray(lift)[:len(out)]/20.)
    out *= np.linalg.norm(gain)/max(np.linalg.norm(out), 1.e-12)
    return out, amount*np.asarray(_PLAIN_LOSS[wire])


def partial_split(wire, fret, order):
    """Secondary polarization amplitude for H3/H4 near pickup cancellations.

    Smooth across neighbouring frets. Avoid extrapolating the last measured
    position into the highest register or boosting a strong low-fret mode.
    """
    positions = (0., 2., 4., 6., 8., 10., 12., 14., 16., 18., 21.)
    curves = (
        ((0., 0., 0., 0., 0., .14, .18, .12, 0., 0., 0.),
         (0., 0., .12, .14, .12, 0., 0., 0., .15, .16, 0.)),
        ((0., 0., 0., 0., .14, .23, .24, .24, .22, .25, 0.),
         (0., 0., .20, .25, .30, .32, .27, 0., 0., 0., 0.)),
        ((0., 0., 0., .13, .18, .15, .12, 0., 0., 0., 0.),
         (0., .23, .30, .20, 0., 0., 0., 0., .18, .20, 0.)),
    )
    return float(np.interp(fret, positions, curves[wire][order-3]))


def plain_response(wire, gain, hardness, amount):
    """Relative excitation and additional modal losses on plain EG-IPT strings."""
    lift = ((0., 2.5, 6., 4., 2., 2.),
            (0., 3., 6., 4., 3., 5.),
            (0., 0., 5., 4., 1., 4.))[wire]
    # Avoid adding the soft-pick compensation on an already hard stroke.
    weight = amount*np.interp(hardness, (.4, .7, 1.), (1., .48, 0.))
    out = gain.copy()
    out[:6] *= 10.**(weight*np.asarray(lift)[:len(out)]/20.)
    out *= np.linalg.norm(gain)/max(np.linalg.norm(out), 1.e-12)
    return out, amount*np.asarray(_PLAIN_LOSS[wire])


def pick_edge(wire, hz):
    """Initial and settled partial corrections in dB, high E first.

    Pool the broad pick response across strings. Around 2.3 kHz the
    strongest excess is on the plain high E and B strings.
    """
    mid = np.exp(-0.5 * (np.log2(hz / 2290.0) / 0.19) ** 2)
    high = np.exp(-0.5 * (np.log2(hz / 3650.0) / 0.47) ** 2)
    body = (-6.0, -3.0, 0.0, -1.5, -1.5, 0.0)[wire] * mid
    return body - 3.0 * high, body + 1.5 * high


def fret_gains(gain, h, ratio, interval, amount, pick=None, *, neck_profile="standard", bridge_only=False):
    """Excitation after a left-hand stop, without a second pick stroke.

    Reduce the comb of the nominal pick and redistribute partials according
    to the separation of the two stops. Effective weights fitted separately
    on ascending and descending EG-IPT HB-couple transitions (1-3 frets).
    """
    point, follow, spread = (BRIDGE_PROFILE if bridge_only else NECK_PROFILES[neck_profile])[-3:]

    def relative(position, width):
        blur = np.exp(-2. * (np.pi * width * h)**2)
        power = blur * np.sin(np.pi * position * h)**2 + .5 * (1.-blur)
        return 10. * np.log10(power / power[0])

    scale = ratio**follow
    comb = relative(min(.96, (point if pick is None else pick)*scale), spread*scale)
    span = 1. - 2.**(-min(abs(interval), 3.) / 12.)
    finger = relative(span, .014)
    a, b = (.64, .51) if interval > 0 else (.86, .24)
    # Do not extrapolate deep cancellations to unmeasured partials.
    delta = np.clip(-a*comb - b*finger, -9., 9.) * np.clip((14.-h)/4., 0., 1.)
    shaped = gain * 10.**(amount * delta / 20.)
    return shaped * (np.linalg.norm(gain) / max(np.linalg.norm(shaped), 1.e-12))


def fret_damping(wire, hz, descending, *, neck_only=False):
    """Modal level change in dB as the fretting hand takes over excitation."""
    if descending:
        mid = (0., 0., -1., -1.5, -.5, -2.)[wire]
        high = (-.5, -.5, -1.5, -5., -4., -4.)[wire]
        edge = (0., 1., -.5, -7., -7., -5.)[wire]
    else:
        mid = (0., 0., -1., -2.5, -1., .5)[wire]
        high = (.5, -3., -2.5, .5, -1.5, 3.)[wire]
        edge = (-1., -1., -1., -3., -3., 2.)[wire]
    db = np.interp(hz, (480., 800., 1600., 2700., 5000., 7800.), (0., mid, high, edge, edge, 0.))
    if neck_only:
        # HB-neck loses too much of the newly excited upper modes on low
        # strings. Restore the midrange briefly, without boosting pick noise.
        body = (0., 0., 2., 0., 2., 3.)[wire]
        presence = ((0., 0., 2., 4., 8., 10.) if descending else (0., 0., 4., 4., 7., 6.))[wire]
        air = (0., 0., 2., 0., 3., 2.)[wire]
        db += np.interp(hz, (480., 800., 1450., 2100., 3100., 5200.),
                        (0., body, presence, presence, air, 0.))
    return db


def fret_tap(wire, sr, length, descending):
    """Short damped wire impact at the new stop, before the pickup filter."""
    t = np.arange(min(round(.013*sr), length))/sr
    wave = np.zeros_like(t)
    for hz, strength in ((2790., 1.), (3460., .66), (4970., .24)):
        if hz < .43*sr:
            wave += strength*np.sin(2.*np.pi*hz*t)
    gain = (.021, .025, .017, .011, .009, .008)[wire]
    if descending:
        gain *= .6
    fade = np.clip(((len(t)-1)/sr-t)/.003, 0., 1.)
    return gain*wave*(-np.expm1(-t/.00025))*np.exp(-t/.003)*fade


def high_e_attack(amount, hz):
    """High E bridge humbucker, dB offsets relative to the stock picked voice.

    The strongest excess on IDMT-SMT-GUITAR Ibanez bridge DI is in
    H5–H6 during the initial pluck. Ease off quickly to keep the sustain.
    """
    steps = (
        (.035, (0., 0., 1.3, 1.7, -3., -5., -4., -4., -4., -4.)),
        (.105, (0., -.4, .7, 1.4, -.5, -2., -1., -1., -1., -1.)),
        (.170, (0., -1., .4, 1.3, 0., -1., 0., 0., 0., 0.)),
        (.300, (0., -1.7, 0., 1.6, 0., 0., 0., 0., 0., 0.)),
        (.600, (0.,)*10),
    )
    # At high frets H3/H4 enter the same presence band as H5/H6
    # on lower notes. Avoid boosting that band as the register rises.
    db = np.array([row for _, row in steps])
    mix = np.interp(hz*np.array([3., 4.]), [2100., 2600.], [0., 1.])
    db[:, 2:4] += (db[:, 4:5]-db[:, 2:4])*mix
    return tuple((step[0], *row.tolist()) for step, row in zip(steps, 10.**(amount*db/20.), strict=True))


def pull_off_gain(wire, fret, steps, amount):
    """Relative arrival level from 85 EG-IPT two-pickup pull-offs.

    Fit the level drop from the previous note, not the absolute level.
    Bound the target below unity at equal touch so a run of releases
    cannot build up gain near the nut.
    """
    delta = .36 - .506*(fret-7.) - .443*(min(steps, 5.)-2.) + .717*(wire-2.5)
    return .70 * 10.**(amount * np.clip(delta, -7., 3.) / 20.)


def fret_excitation(gain, wire, h, interval, amount, ratio):
    """Relative mode energy at a left-hand stop on the warm bridge.

    Hammering the lower strings feeds several low modes. The finger
    releasing a treble string gives a narrower pulse around H5–H6.
    Preserve the signs and total modal power of the incoming note.
    """
    if interval > 0 and wire >= 3:
        strength = (5., 6., 7.)[wire-3]
        db = strength*np.interp(h, (1., 2., 4., 6., 10., 14.), (0., .72, 1., 1., .42, 0.))
    elif interval < 0 and wire < 2:
        # Near the nut a fixed boost overstates the finger release.
        weight = np.interp(12.*np.log2(ratio), (4., 10.), (0., 1.))
        db = weight*np.interp(h, (1., 3., 4., 5., 6., 8.), (0., 0., 2., 5., 4., 0.))
    else:
        return gain
    shaped = gain * 10.**(amount * db / 20.)
    return shaped * (np.linalg.norm(gain) / max(np.linalg.norm(shaped), 1.e-12))


def bridge_response(wire, h, hz):
    """Settled level and short-lived excess for the bridge humbucker.

    The bridge signal from the wound strings has a bright pick pulse,
    but its high partials settle much faster than the plain strings.
    """
    band = np.clip((hz - 800.)/1400., 0., 1.)
    if wire < 2:
        return -1.5*np.maximum(0., np.log2(h/3.)) + 3.*np.clip((hz-1700.)/1100., 0., 1.), 0.
    if wire == 2:
        return -2.5*band, 2.5*band
    order = np.clip(np.log2(h/3.), 0., 1.75)
    return -17.*band, np.minimum(11., 6.*band + 4.*order)


def warm_bridge(wire, h, hz):
    """Relative modal shelf for the EG-IPT bridge humbucker's high E and B.

    The first two modes carry the body. Upper modes settle to a darker
    balance than the Ibanez bridge reference. Retain the short pick pulse
    on high E, where the residual grows after the first 70 ms.
    """
    if wire >= 2:
        return 0., 0.
    start = (2., 2.5)[wire]
    span = np.clip((h-start)/1.6, 0., 1.)
    band = np.clip((hz-750.)/1300., 0., 1.)
    loss = span * (4.+5.*band)
    return -loss, .68*loss if wire == 0 else 0.


def modes(i, h, ratio, hz, position, pick, touch, *, neck_only=False, neck_profile="standard", bridge_only=False,
          bridge_profile="standard"):
    level, slope, lift, phase = envelope(
        PARAMETERS, i, h, ratio, hz, position, pick, neck_only=neck_only, neck_profile=neck_profile,
        bridge_only=bridge_only
    )
    level += 5.5 * touch * np.log2(h)
    lift = np.clip(lift, -5., 9.)
    if bridge_only:
        settled, transient = bridge_response(i, h, hz*h)
        level += settled
        lift += transient
        if bridge_profile == "warm":
            settled, transient = warm_bridge(i, h, hz*h)
            level += settled
            lift += transient
    # Normalize at the bridge, before the electrical load. Keep the
    # established flex pick drive level for gain staging with pedals.
    amp = 10.0 ** (level / 20.0)
    gain = -np.copysign(0.48 * amp / np.linalg.norm(amp), phase)
    return gain, slope, lift, 0.067
