"""Piano key and pedal motion. All release losses are cumulative."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace

import numpy as np


def damper_motions(events, points, tempo, horizon, *, reopen=False):
    """Build post-key motion for active notes on one track.

    At equal beats the new pedal state applies before key release. When
    the pedal comes off, a repeated key that is still held keeps that
    key's earlier vibrations alive. Use exact beats to group changes,
    then map each boundary separately through the tempo map.

    When reopen is enabled, later presses also lift the damper without
    a pedal. Only the remaining vibration can ring under the new stroke.
    """
    if not reopen and not any(depth for _, depth in points):
        return {}
    axis, levels = zip(*points, strict=True) if points else ((), ())
    by_pitch = defaultdict(list)
    for i, e in enumerate(events):
        by_pitch[e.pitch].append((i, e))
    result = {}
    for notes in by_pitch.values():
        # Merge overlapping physical key holds on this pitch.
        holds = []
        for _, e in sorted(notes, key=lambda it: it[1].time):
            if holds and holds[-1][1] > e.time:
                holds[-1] = (holds[-1][0], max(holds[-1][1], e.end))
            else:
                holds.append((e.time, e.end))
        ends = [b for _, b in holds]
        for i, e in notes:
            up = tempo.seconds(e.end)
            j = bisect_right(axis, e.end)
            lift = levels[j-1] if j else 0.
            changes = {e.end: lift}
            for k in range(j, len(axis)):
                if tempo.seconds(axis[k])-up >= horizon:
                    break
                changes[axis[k]] = levels[k]
            if not reopen and not any(changes.values()):
                continue
            # Only holds ending later than this release can affect its tail.
            k = bisect_right(ends, e.end)
            while k < len(holds):
                start, end = holds[k]
                if tempo.seconds(start)-up >= horizon:
                    break
                start = max(start, e.end)
                p = bisect_right(axis, start)
                if reopen or (start == e.end and lift) or (p and levels[p-1]):
                    for at in list(changes):
                        if start <= at < end:
                            changes[at] = 1.
                    changes[start] = 1.
                    if tempo.seconds(end)-up < horizon:
                        q = bisect_right(axis, end)
                        changes[end] = levels[q-1] if q else 0.
                k += 1
            if not any(changes.values()):
                continue
            motion = []
            for beat, depth in sorted(changes.items()):
                if not motion or motion[-1][1] != depth:
                    motion.append((tempo.seconds(beat)-up, depth))
            result[i] = tuple(motion)
    return result


def _motion(motion):
    if not motion:
        motion = ((0., 0.),)
    if (motion[0][0] != 0. or any(not np.isfinite(t) or not 0 <= v <= 1 for t, v in motion)
            or any(t >= u for (t, _), (u, _) in zip(motion[:-1], motion[1:], strict=True))):
        raise ValueError('damper motion must start at zero and increase, with lift in [0,1]')
    return motion


def release_curve(motion, pitch, sr, limit, release, felt):
    """Amplitude following key-off, including partial lift and re-pedalling.

    The intermediate lift law is a bounded interpolation. The fitted end
    points use isolated MAPS staccato attacks, not half-pedal recordings.
    The two losses describe a rapid contact and a smaller lingering tail.
    """
    motion = _motion(motion)
    if felt:
        rate = np.interp(pitch, (25., 45., 60., 72., 86.), (38.19, 205.75, 355.83, 450., 450.))
        rate *= .18/release
        delay = .0502*(1.-motion[0][1])**2
        stop = .012+65./(.1894*rate)
    else:
        delay, stop = 0., release
    exposure = _exposure(motion, sr, limit, stop, delay)
    if felt:
        active = np.maximum(0., exposure-delay)
        loss = rate*(active+.012*np.expm1(-active/.012))
        return .8*10.**(-loss/20.)+.2*10.**(-loss*.1894/20.)
    x = np.minimum(exposure/release, 1.)
    return (np.exp(-5.*x)-np.exp(-5.))/(1.-np.exp(-5.))


def _exposure(motion, sr, limit, stop, delay):
    """Seconds in effective contact. Lifting a damper freezes accrued loss."""
    elapsed = 0.
    segments = []
    for i, (start, depth) in enumerate(motion):
        if start >= limit:
            break
        end = min(limit, motion[i+1][0]) if i+1 < len(motion) else limit
        contact = (1.-depth)**2
        if contact:
            end = min(end, start+(stop+delay-elapsed)/contact)
        segments.append((start, end, contact, elapsed))
        elapsed += contact*(end-start)
        if elapsed >= stop+delay-1e-12:
            break
    exposure = np.zeros(round(segments[-1][1]*sr))
    for start, end, contact, before in segments:
        a, b = round(start*sr), round(end*sr)
        exposure[a:b] = before+contact*np.maximum(0., np.arange(a, b)/sr-start)
    return exposure


# Fitted to close-miked MAPS ST and NO exercises on damped keys.
# Fast and slow loss (dB/s), slow amplitude, onset lag (ms), and the
# changes to loss rate and slow share for the upper partials.
_KEYS = (24., 35., 45., 56., 66., 76., 86.)
_PROFILE = (
    (35., 128.452, 231.799, 337.798, 387.815, 452.958, 502.837),
    (10., 15.104, 24.868, 46.342, 20.766, 63.786, 52.348),
    (.650, .650, .569, .319, .040, .092, .212),
    (68.730, 72.957, 66.320, 60.046, 57.152, 48.005, 25.),
    (-.066, .750, .480, .217, -.030, -.251, -.320),
    (-.321, -.440, -.527, -.600, -.295, .153, .600),
)


def graded_curves(motion, pitch, sr, limit, release, *, preparation=0., felt_return=0., pedal_contact=0.,
                  treble_catch=0.):
    """Independent post-contact gains for the fundamental and overtone group."""
    motion = _motion(motion)
    fast, slow, share, lag, rate_change, mix_change = (np.interp(pitch, _KEYS, a) for a in _PROFILE)
    scale = .18/release
    delay = lag*.001*(1.-motion[0][1])**2*(1.-preparation)
    if felt_return:
        # A returning pedal damper travels before it starts absorbing
        # energy. On a dry key the finger already started the return.
        # Use exposure time so re-pedalling freezes accrued losses.
        depth = motion[0][1]
        travel = np.interp(pitch, (24., 40., 58., 68., 76., 88.), (.028, .032, .022, .014, 0., 0.))
        delay *= 1. - felt_return*.52
        delay += felt_return*travel*depth**2*(1.-preparation)
        # The slow component carries the remaining vibration after
        # the initial impact. Preserve the fast component's rate.
        relief = np.interp(pitch, (24., 36., 45., 56., 66., 76., 88.), (0., .14, .38, .44, .36, .12, 0.))
        slow *= 1. - felt_return*relief
    budget = .012+65./(min(fast, slow)*scale*min(1., 1.+rate_change))
    exposure = _exposure(motion, sr, limit, budget, delay)
    if treble_catch and pitch < 89. and motion[0][1] == 0.:
        # A brief key stroke delays first contact. The felt catches up
        # on the same exposure clock, so re-pedalling freezes both losses.
        lag = np.interp(pitch, (72., 76., 86.), (0., .015, .035))
        phase = np.clip((exposure-.14)/.10, 0., 1.)
        exposure -= lag*treble_catch*(1.-preparation)*(1.-phase**2*(3.-2.*phase))
    if pedal_contact and felt_return and depth and travel:
        # Felt starts brushing the string before the damper fully seats.
        # Express the transition in accumulated contact time so lifting
        # the pedal again freezes the loss. Restore the original curve
        # after seating without increasing the envelope at any point.
        fraction = np.interp(pitch, (24., 40., 52., 68.), (.32, .48, .74, .90))
        advance = pedal_contact*felt_return*travel*depth**2*(1.-preparation)*fraction
        u = np.clip((exposure-.045)/.060, 0., 1.)
        delay = delay - advance*(1.-u*u*(3.-2.*u))
    active = np.maximum(0., exposure-delay)
    contact = scale*(active+.012*np.expm1(-active/.012))

    def gains(time, mix):
        return (1.-mix)*10.**(-fast*time/20.) + mix*10.**(-slow*time/20.)

    return gains(contact, share), gains(contact*(1.+rate_change), np.clip(share*(1.+mix_change), .01, .85))


def render_graded(render_key, v, ctx, rng, *, limit, release, felt_return=0., pedal_contact=0.,
                  treble_catch=0.):
    """Damp string modes but let the independently excited board decay naturally."""
    strike = getattr(v, 'strike', None)
    early = strike.preparation if strike is not None else 0.
    if treble_catch:
        treble_catch *= np.interp(v.dur, (.025, .12), (1., 0.))
    low, high = graded_curves(v.damper_motion, v.pitch, ctx.sr, limit, release, preparation=early,
                              felt_return=felt_return, pedal_contact=pedal_contact, treble_catch=treble_catch)
    gate = ctx.samples(v.dur)
    n = gate+len(low)
    extended = replace(v, dur=n/ctx.sr, damper_motion=())
    wave = render_key(extended, ctx, rng, damping=(gate, low, high))[:n].copy()
    fade = min(len(low), ctx.samples(.01))
    if fade:
        wave[-fade:] *= np.linspace(1., 0., fade)
    return wave


def render_release(render_key, v, ctx, rng, *, limit, release, felt):
    """Produce a freely held carrier until attenuation, then close smoothly.

    Extending the internal gate keeps the original strike and the full
    string model. The score, note-off tick and all onset times are untouched.
    """
    tail = release_curve(v.damper_motion, v.pitch, ctx.sr, limit, release, felt)
    gate = ctx.samples(v.dur)
    n = gate+len(tail)
    carrier = render_key(replace(v, dur=n/ctx.sr, damper_motion=()), ctx, rng)[:n].copy()
    carrier[gate:] *= tail
    # The cap also applies when the performance leaves the pedal down.
    fade = min(len(tail), ctx.samples(.01))
    if fade:
        carrier[-fade:] *= np.linspace(1., 0., fade)
    return carrier
