"""Motion at the end of one picked note as the next attack approaches.

Numerical envelopes inferred on the P2 A scale of Guitar-TECHS. The brief
remaining vibration is generated here, independently of any recorded signal.
"""

from __future__ import annotations

from itertools import groupby

import numpy as np

from notes.engine.dsp import filt, stable_seed


def pairs(events, tempo):
    """Eligible monophonic neighbours, keyed by outgoing score event index.

    A chord has no single destination. Do not assign multiple landings
    inside it, touch overlapping notes on other strings or alter legato.
    """
    result = {}
    groups = [list(g) for _, g in groupby(enumerate(events), key=lambda p: p[1].time)]
    for left, right in zip(groups[:-1], groups[1:], strict=True):
        if len(left) != 1 or len(right) != 1:
            continue
        i, a = left[0]
        _, b = right[0]
        wire = a.param("string")
        target = b.param("string")
        if wire is None or target is None or b.param("legato") or a.param("palm_mute"):
            continue
        if not (a.vel and b.vel) or (a.end > b.time and wire != target):
            continue
        start = tempo.seconds(a.time)
        end = tempo.seconds(a.end)
        following = tempo.seconds(b.time)
        if following - end > 0.120 or following - start < 0.038:
            continue
        result[i] = (following - start, b.pitch - a.pitch if wire == target else None)
    return result


# Seconds before key-off and rate of pitched energy loss in dB/s.
# The bass strings take longer to reach the quiet part of a crossing.
LEAD = (0.037, 0.033, 0.032, 0.032, 0.031, 0.029)
LOSS = (1240.0, 1160.0, 1020.0, 920.0, 765.0, 550.0)


def return_motion(wave, voice, ctx, interval, semitones, amount, seed):
    """Brake the outgoing vibration, then excite a much quieter contact sound.

    interval is onset to onset, independent of the written gate. The gesture
    compresses for short notes. Existing chokes and expression are applied
    afterward. The new note itself is left on the original sample clock.
    """
    if not amount or not len(wave):
        return wave
    i = voice.params["string"] - 1
    gate = min(voice.dur, interval)
    scale = min(1.0, gate / 0.130)
    lead = LEAD[i] * scale
    start = ctx.samples(gate - lead)
    stop = ctx.samples(interval)
    if start < 2 or start >= len(wave) or stop <= start:
        return wave
    # Stay within the note's own buffer when the gesture is blended out.
    # An active contact may occupy the remaining gap, up to 120 ms.
    size = max(len(wave), stop)
    result = np.pad(wave, (0, size - len(wave)))
    t = np.arange(size - start) / ctx.sr
    ramp = 0.014 * scale
    u = np.minimum(t, ramp)
    integral = t - u + 0.5 * u * u / ramp
    loss = LOSS[i] * integral / scale
    result[start:] *= 10 ** (-amount * loss / 20.0)
    level = np.sqrt(np.mean(wave[max(0, start - ctx.samples(0.065)) : start] ** 2))
    if not level:
        return result
    rng = np.random.default_rng(stable_seed("return", seed))
    t = t[: stop - start]
    # The string moves when the finger lifts. In a descending single-string
    # passage the next stop often already carries that small vibration.
    step = 0.0 if semitones is None else float(np.clip(semitones, -5, 5))
    shift = step * (0.92 if step < 0 else (0.25 if i < 3 else 0.68))
    freq = voice.freq * np.exp2(shift / 12.0)
    duration = (stop - start) / ctx.sr
    v = np.maximum(0.0, t - 0.37 * lead)
    env = (1.0 - np.exp(-v / (0.008 * scale))) * np.exp(-v / 0.084)
    phase = 2 * np.pi * freq * (v + 0.0018 * (1.0 - np.exp(-v / 0.019)))
    y = np.zeros_like(t)
    for k, g in enumerate((1.0, 0.28, 0.13, 0.06), 1):
        if freq * k < 0.4 * ctx.sr:
            y += g * np.sin(k * phase + rng.uniform(-np.pi, np.pi))
    # A muted impact and the run-in of the pick feed different frequency bands.
    noise = rng.normal(size=len(t)) * np.sqrt(ctx.sr / 48000.0)
    knock = filt(noise, "bandpass", min(540.0, 0.22 * ctx.sr), ctx.sr, 1.05)
    rasp = filt(noise, "bandpass", min(2250.0, 0.31 * ctx.sr), ctx.sr, 0.92)
    pre = np.exp((t - duration) / 0.009)
    envelope = np.sin(0.5 * np.pi * np.clip((duration - t) / 0.004, 0.0, 1.0)) ** 2
    gesture = 0.099 * env * y + 0.18 * env * knock + pre * (0.08 * knock + 0.052 * rasp) * (1.0 - np.exp(-t / 0.003))
    result[start:stop] += amount * level * envelope * gesture
    return result
