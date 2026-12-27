"""Piano key and pedal motion. All release losses are cumulative."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace

import numpy as np


def damper_motions(events, points, tempo, horizon):
    """Build post-key motion for active notes on one track.

    At equal beats the new pedal state applies before key release. When
    the pedal comes off, a repeated key that is still held keeps that
    key's earlier vibrations alive. Use exact beats to group changes,
    then map each boundary separately through the tempo map.
    """
    if not any(depth for _, depth in points):
        return {}
    axis, levels = zip(*points, strict=True)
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
            if not any(changes.values()):
                continue
            # Look up only key holds which overlap a pedal release.
            k = bisect_right(ends, e.end)
            while k < len(holds):
                start, end = holds[k]
                if tempo.seconds(start)-up >= horizon:
                    break
                start = max(start, e.end)
                p = bisect_right(axis, start)
                # With no pedal a later attack is a new independent stroke.
                if (start == e.end and lift) or (p and levels[p-1]):
                    for at in list(changes):
                        if start <= at < end:
                            changes[at] = 1.
                    changes[start] = 1.
                    if tempo.seconds(end)-up < horizon:
                        q = bisect_right(axis, end)
                        changes[end] = levels[q-1] if q else 0.
                k += 1
            motion = []
            for beat, depth in sorted(changes.items()):
                if not motion or motion[-1][1] != depth:
                    motion.append((tempo.seconds(beat)-up, depth))
            result[i] = tuple(motion)
    return result


def release_curve(motion, pitch, sr, limit, release, felt):
    """Amplitude following key-off, including partial lift and re-pedalling.

    The intermediate lift law is a bounded interpolation. The fitted end
    points use isolated MAPS staccato attacks, not half-pedal recordings.
    The two losses describe a rapid contact and a smaller lingering tail.
    """
    if not motion:
        motion = ((0., 0.),)
    if (motion[0][0] != 0. or any(not np.isfinite(t) or not 0 <= v <= 1 for t, v in motion)
            or any(t >= u for (t, _), (u, _) in zip(motion[:-1], motion[1:], strict=True))):
        raise ValueError('damper motion must start at zero and increase, with lift in [0,1]')
    if felt:
        rate = np.interp(pitch, (25., 45., 60., 72., 86.), (38.19, 205.75, 355.83, 450., 450.))
        rate *= .18/release
        delay = .0502*(1.-motion[0][1])**2
        stop = .012+65./(.1894*rate)
    else:
        delay, stop = 0., release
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
    if felt:
        active = np.maximum(0., exposure-delay)
        loss = rate*(active+.012*np.expm1(-active/.012))
        return .8*10.**(-loss/20.)+.2*10.**(-loss*.1894/20.)
    x = np.minimum(exposure/release, 1.)
    return (np.exp(-5.*x)-np.exp(-5.))/(1.-np.exp(-5.))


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
