"""Choose a less bright position for a picked steel-string melody."""

from dataclasses import replace
from math import isfinite

import numpy as np

from notes.engine.instruments.strings import _STANDARD_TUNING

_OPEN = _STANDARD_TUNING[::-1]


def pick_brightness(audio, sr):
    """Median 1.8–5.2 kHz power share in the first 100 ms of a mono pluck, in dB."""
    x = np.asarray(audio, dtype=float)
    if type(sr) is not int or sr < 12000 or x.ndim != 1 or len(x) < sr//10 or not np.isfinite(x).all():
        raise ValueError("expected finite mono audio at 12 kHz or higher")
    hop = round(.001*sr)
    energy = np.mean(x[:len(x)//hop*hop].reshape(-1, hop)**2, axis=1)
    peak = energy[:350].max()
    if peak < 1.e-14:
        raise ValueError("silent pluck")
    start = hop*int(np.argmax(energy > .12**2*peak))
    x = x[start:start+round(.1*sr)]
    if len(x) < round(.1*sr):
        raise ValueError("need 100 ms after onset")
    width = round(.04*sr)
    frames = np.lib.stride_tricks.sliding_window_view(x, width)[::round(.005*sr)]
    f = np.fft.rfftfreq(width, 1./sr)
    power = abs(np.fft.rfft(frames*np.hanning(width)))**2
    total = power.sum(axis=1)
    band = power[:, (f >= 1800) & (f < 5200)].sum(axis=1)
    valid = total > max(1.e-15, .001*total.max())
    if not valid.any():
        raise ValueError("no sustained pluck")
    return float(10.*np.log10(max(1.e-10, np.median(band[valid]/total[valid]))))


def _table(levels):
    table = {}
    for wire, pitch, velocity, db in levels:
        if (type(wire) is not int or not 1 <= wire <= 6 or not 0 <= pitch-_OPEN[wire-1] <= 20
                or not 0 < velocity <= 1 or not isfinite(db) or db > 0):
            raise ValueError("invalid measured position")
        table.setdefault((wire, pitch), {}).setdefault(velocity, []).append(db)
    return table


def _estimate(table, wire, note):
    points = table.get((wire, note.pitch))
    if not points:
        return None
    axis = sorted(points)
    return float(np.interp(note.vel, axis, [np.median(points[v]) for v in axis]))


def mellow_positions(events, levels, *, preview=None, minimum_db=2., max_fret=19, max_shift=8):
    """Revoice a time-ordered, explicitly fingered melody from measured brightness.

    Levels are (string, MIDI pitch, velocity, dB) rows. Interpolate only
    between velocities at the same stop. Move adjacent legato notes together.
    Keep chords, explicit mutes, open strings and unmeasured attacks intact.
    If preview levels from a renderer are supplied, require the same
    direction of change there. A linked note may brighten by at most 2 dB.
    """
    if (type(minimum_db) not in (int, float) or not isfinite(minimum_db) or minimum_db <= 0
            or type(max_fret) is not int or not 1 <= max_fret <= 20
            or type(max_shift) is not int or not 0 <= max_shift <= 20):
        raise ValueError("invalid position limits")
    table = _table(levels)
    checks = [table] if preview is None else [table, _table(preview)]

    line = list(events)
    if not line:
        return ()
    wires = [e.param("string") for e in line]
    locked = set()
    groups = []
    sounding = []
    for i, (e, wire) in enumerate(zip(line, wires, strict=True)):
        if (type(wire) is not int or not 1 <= wire <= 6 or not e.pitched or e.track != line[0].track
                or not 0 <= e.pitch-_OPEN[wire-1] <= 20 or (i and e.time < line[i-1].time)):
            raise ValueError("expected a sorted guitar line with playable string numbers")
        if not e.vel or e.param("damp_strings") or e.param("palm_mute") or e.pitch == _OPEN[wire-1]:
            locked.add(i)
        sounding = [q for q in sounding if line[q].end > e.time]
        if sounding:
            locked.update(sounding)
            locked.add(i)
        sounding.append(i)
        if e.param("legato"):
            if not i or wire != wires[i-1]:
                raise ValueError("legato must follow a note on the same string")
            groups[-1].append(i)
        else:
            groups.append([i])

    def fret(i):
        return line[i].pitch-_OPEN[wires[i]-1]

    for group in groups:
        if locked.intersection(group):
            continue
        i, j = group[0], group[-1]
        attack = line[i]
        current = wires[i]
        old = _estimate(table, current, attack)
        if old is None:
            continue
        choices = []
        for wire, key in enumerate(_OPEN, 1):
            level = _estimate(table, wire, attack)
            if level is None or level > old-minimum_db or abs(wire-current) != 1:
                continue
            if any(not 1 <= line[q].pitch-key <= max_fret for q in group):
                continue
            if any(wire in (e.param("damp_strings") or ()) for e in line[i:j+2]):
                continue
            if i and abs(attack.pitch-key-fret(i-1)) > max_shift:
                continue
            if j+1 < len(line) and abs(line[j].pitch-key-fret(j+1)) > max_shift:
                continue
            pairs = [(q, _estimate(t, current, line[q]), _estimate(t, wire, line[q]))
                     for t in checks for q in group]
            if all(a is not None and b is not None and (b < a if q == i else b <= a+2.)
                   for q, a, b in pairs):
                choices.append((level, wire))
        if choices:
            _, target = min(choices)
            for q in group:
                wires[q] = target
                params = tuple((k, target if k == 'string' else v) for k, v in line[q].params)
                line[q] = replace(line[q], params=params)
    return tuple(line)


def verify_positions(original, proposed, tempo, before, after, sr, *, minimum_db=1., level_limit=3.):
    """Keep only moves confirmed on aligned mono renders of the full melody.

    Both stems start at score time zero. Measure each changed note over
    the first 140 ms, rejecting a whole slur if any stop brightens or
    the level changes too much. Re-render the returned events for playback.
    """
    a, b = tuple(original), tuple(proposed)
    if len(a) != len(b) or type(sr) is not int or sr < 12000:
        raise ValueError("expected matching events and a sample rate of at least 12 kHz")
    if not (0 < minimum_db <= 100 and 0 <= level_limit <= 100):
        raise ValueError("invalid verification limits")
    signals = [np.asarray(x, dtype=float) for x in (before, after)]
    if any(x.ndim != 1 or not np.isfinite(x).all() for x in signals):
        raise ValueError("expected finite mono renders")
    result = list(b)
    start = 0
    for i, (old, new) in enumerate(zip(a, b, strict=True)):
        stripped = tuple(replace(e, params=tuple(p for p in e.params if p[0] != 'string')) for e in (old, new))
        if stripped[0] != stripped[1]:
            raise ValueError("only string changes are allowed")
        if not old.param("legato"):
            start = i
        if old == new:
            continue
        offset = round(tempo.seconds(old.time)*sr)
        size = round(.14*sr)
        x, y = (u[offset:offset+size] for u in signals)
        if len(x) != size or len(y) != size:
            raise ValueError("render does not cover changed note")
        try:
            change = pick_brightness(x, sr)-pick_brightness(y, sr)
        except ValueError:
            change = -np.inf
        level = 10.*np.log10((y@y+1.e-15)/(x@x+1.e-15))
        if change < (minimum_db if i == start else 0.) or abs(level) > level_limit:
            end = i+1
            while end < len(a) and a[end].param("legato"):
                end += 1
            result[start:end] = a[start:end]
    return tuple(result)
