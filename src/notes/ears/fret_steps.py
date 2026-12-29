"""Locate repeated fret-change exercises on an isolated guitar string."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import resample_poly

from notes.ears.pick_envelopes import fit_fret_level
from notes.ears.transcribe import pitch_track
from notes.engine.base import RenderContext
from notes.engine.instruments.steel import SteelGuitar
from notes.engine.instruments.strings import _STANDARD_TUNING
from notes.engine.steel_link import LinkedPluck, Stop


@dataclass(frozen=True)
class FretStep:
    change: float
    pitch: int
    fret_level_db: float
    interval: int = 1


def fit_hammer_level(steps):
    """Estimate SteelGuitar.hammer_on_db from ascending drills at equal touch.

    Pool repetitions by destination pitch to avoid weighting one fret
    more heavily just because the player repeated it more often.
    """
    groups = {}
    for step in steps:
        if not isinstance(step, FretStep) or step.interval <= 0 or not -24 <= step.fret_level_db <= 6:
            raise ValueError("expected ascending fret steps")
        groups.setdefault(step.pitch, []).append(step.fret_level_db)
    if len(groups) < 3:
        raise ValueError("expected at least three destination pitches")
    return float(np.median([np.median(group) for group in groups.values()]))


def hammer_bands(audio, sr, step):
    """Relative H1–H5 levels (dB) in two 40 ms windows after a left-hand stop."""
    if type(sr) is not int or not 12000 <= sr <= 192000 or not isinstance(step, FretStep):
        raise ValueError("expected a fret step and sample rate in 12000..192000")
    x = np.asarray(audio, dtype=float)
    if (x.ndim != 1 or not np.isfinite(x).all() or not 0 <= step.change <= len(x)/sr-.11
            or not 41 <= step.pitch <= 84):
        raise ValueError("expected finite mono audio through 110 ms after the change")
    hz = 440.*2**((step.pitch-69)/12.)
    size = 1 << int(.16*sr).bit_length()
    freq = np.fft.rfftfreq(size, 1/sr)
    result = []
    for offset in (.015, .070):
        first = round((step.change+offset)*sr)
        u = x[first:round((step.change+offset+.04)*sr)]
        p = abs(np.fft.rfft(u*np.hanning(len(u)), size))**2
        if p.sum() < 1.e-14:
            raise ValueError("silent hammer-on")
        bands = [p[abs(freq-hz*i) < .22*hz].sum()/p.sum() for i in range(1, 6)]
        result.append(10*np.log10(1.e-6+np.array(bands)))
    return np.array(result)


def fit_hammer_response(pairs):
    """Fit bounded dB corrections per string, interval and destination fret.

    Pass (string, FretStep, recorded bands, synthesized bands) rows.
    Take medians over repeated strokes, then smooth over nearby frets.
    Never transfer a response between intervals or across strings.
    """
    groups = {}
    for wire, step, ref, syn in pairs:
        if type(wire) is not int or not 1 <= wire <= 6 or not isinstance(step, FretStep):
            raise ValueError("expected string number and fret step")
        fret = step.pitch-_STANDARD_TUNING[6-wire]
        if type(step.interval) is not int or type(fret) is not int or not 1 <= step.interval <= fret <= 20:
            raise ValueError("expected a playable ascending interval")
        a, b = np.asarray(ref, float), np.asarray(syn, float)
        if a.shape != (2, 5) or b.shape != a.shape or not np.isfinite([a, b]).all():
            raise ValueError("expected two finite 2 by 5 matrices")
        delta = np.maximum(a, -40.)-np.maximum(b, -40.)
        groups.setdefault((wire, step.interval), {}).setdefault(fret, []).extend(delta)
    if not groups:
        raise ValueError("no hammer-ons")
    rows = []
    for (wire, interval), notes in sorted(groups.items()):
        keys = np.array(sorted(notes))
        medians = np.stack([np.median(notes[k], axis=0) for k in keys])
        for fret in range(max(interval, min(notes)-1), min(20, max(notes)+1)+1):
            distance = abs(keys-fret)
            if distance.min() > 1:
                continue
            weights = np.exp(-.5*(distance/2.5)**2)
            change = np.average(medians, axis=0, weights=weights)
            rows.append((wire, interval, fret, *np.clip(.75*change, -8., 8.).tolist()))
    return tuple(rows)


def _odd_partial(y, index, key):
    """Require a resolved odd partial before lowering a suspected octave error."""
    segment = y[index*24+240:index*24+1440]
    spectrum = abs(np.fft.rfft(segment*np.hanning(len(segment)), 4096))
    hz = 440.*2**((key-69)/12.)
    f = np.fft.rfftfreq(4096, 1/12000)
    for order in (1, 3, 5):
        distance = abs(f-hz*order)
        peak = spectrum[distance < .12*hz].max()
        floor = np.median(spectrum[(distance > .24*hz) & (distance < .46*hz)])
        if peak > max(.025*spectrum.max(), 4.*floor):
            return True
    return False


def fret_steps(audio, sr, *, step=1, open_pitch=64, recover=False):
    """Estimate destination time, MIDI pitch and relative level in a one-string drill.

    Supply a signed interval and tuning. A match needs stable pitches on
    either side and at least 260 ms between exercises. Times are on a
    2 ms grid. Pitch changes alone cannot identify the playing technique.
    recover accepts a slower pitch settling on bass strings and checks
    odd harmonics when a strong octave masks the destination fundamental.
    """
    if type(recover) is not bool:
        raise ValueError("recover must be boolean")
    if type(sr) is not int or not 12000 <= sr <= 192000:
        raise ValueError("invalid sample rate")
    if type(step) is not int or not 1 <= abs(step) <= 5:
        raise ValueError("expected a signed interval of 1..5 frets")
    if type(open_pitch) is not int or not 40 <= open_pitch <= 64:
        raise ValueError("expected open MIDI pitch 40..64")
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < .25*sr or not np.isfinite(x).all():
        raise ValueError("expected finite mono guitar audio")
    y = resample_poly(x, 12000, sr)
    track = pitch_track(y, 12000, min(100., 395.*2**((open_pitch-69)/12)), 1200.,
                        hop=24, threshold=.25, floor_db=32)
    keys = 69+12*np.log2(track.f0/440.)
    result = []
    last = -130
    for i in np.flatnonzero(np.isfinite(keys)):
        if i < 36 or i+80 >= len(keys) or i-last < 130:
            continue
        observed = round(float(keys[i]))
        tol = .48 if recover and open_pitch <= 45 else .35
        if abs(keys[i]-observed) > (.48 if tol > .35 else .32):
            continue
        before = keys[i-30:i-6]
        after = keys[i+7:i+56]
        candidates = (observed, observed-12) if recover else (observed,)
        for key in candidates:
            if not (open_pitch <= key <= open_pitch+20 and open_pitch <= key-step <= open_pitch+20):
                continue
            if np.mean(abs(before-key+step) < tol) < .75:
                continue
            matched = abs(after-key) < tol
            if recover:
                octave = abs(after-key-12) < tol
                if (key != observed or matched.mean() < .8) and octave.any() and _odd_partial(y, i, key):
                    matched |= octave
                elif key != observed:
                    continue
            if matched.mean() < .8:
                continue
            change = float(track.t[i])
            result.append(FretStep(change, key, fit_fret_level(y, 12000, change), step))
            last = i
            break
    return tuple(result)


def voice_steel_hammers(source, drills, *, velocity=.66, hardness=.44, interval=1, position_levels=False):
    """Return a steel guitar calibrated from repeated ascending exercises.

    Supply (wire, mono audio, sample rate) or add a fourth element with
    selected FretStep events. Wire 1 is high E. At least three destination
    pitches per supplied string are required. Replace only the measured
    strings' levels and the response for that string and interval.
    With position_levels, use the median of repeated stops on each fret
    and match the level measurement windows. Unmeasured frets retain
    the per-string estimate. A single take cannot set a fret override.
    """
    if not isinstance(source, SteelGuitar) or not source.linked_stops:
        raise ValueError("expected a steel guitar with linked stops")
    if type(interval) is not int or not 1 <= interval <= 5:
        raise ValueError("expected an ascending interval of 1..5 frets")
    if type(position_levels) is not bool:
        raise ValueError("position_levels must be boolean")
    if (type(velocity) not in (int, float) or not 0 < velocity <= 1
            or type(hardness) not in (int, float) or not 0 <= hardness <= 1):
        raise ValueError("invalid calibration touch")
    groups = {}
    for wire, audio, sr, *selection in drills:
        if type(wire) is not int or not 1 <= wire <= 6 or len(selection) > 1:
            raise ValueError("expected wire 1..6 with a single optional selection")
        key = _STANDARD_TUNING[6-wire]
        steps = selection[0] if selection else fret_steps(audio, sr, step=interval, open_pitch=key, recover=True)
        group = groups.setdefault(wire, [])
        for event in steps:
            if (not isinstance(event, FretStep) or event.interval != interval or type(event.pitch) is not int
                    or not key+interval <= event.pitch <= key+20):
                raise ValueError("expected a playable hammer-on of the requested interval")
            group.append((event, hammer_bands(audio, sr, event)))
    if not groups:
        raise ValueError("expected at least one drill")
    old = source.hammer_on_db
    levels = list(old) if isinstance(old, tuple) else [old]*6
    for wire, group in groups.items():
        levels[wire-1] = fit_hammer_level(event for event, _ in group)
    keep = tuple(row for row in source.hammer_response if row[0] not in groups or row[1] != interval)
    positions = [row for row in source.hammer_levels if row[0] not in groups or row[1] != interval]
    if position_levels:
        for wire, group in sorted(groups.items()):
            by_fret = {}
            for event, _ in group:
                fret = event.pitch-_STANDARD_TUNING[6-wire]
                by_fret.setdefault(fret, []).append(event.fret_level_db)
            for fret, values in sorted(by_fret.items()):
                if len(values) >= 2:
                    positions.append((wire, interval, fret, float(np.median(values))))
    model = replace(source, hammer_on_db=tuple(levels), hammer_response=keep, hammer_levels=tuple(positions),
                    match_fret_level=source.match_fret_level or position_levels)
    ctx = RenderContext(24000, 60.)
    pairs = []
    for wire, group in groups.items():
        for i, (event, ref) in enumerate(group):
            # Standardize the preparation. Carry modal phase and pre-stop
            # energy through the same contact overlap used by the mixer.
            rng = np.random.default_rng(117+wire*1000+i)
            a, b = event.pitch-interval, event.pitch
            params = dict(string=wire, pick_hardness=hardness)
            stop = Stop(ctx.samples(.13), ctx.samples(.009), velocity, previous_pitch=a, next_pitch=b)
            first = LinkedPluck(440.*2**((a-69)/12), a, .13, velocity, params, outgoing=stop)
            second = LinkedPluck(440.*2**((b-69)/12), b, .16, velocity, dict(params, legato=True), incoming=stop)
            model.voice(first, ctx, rng)
            y = model.voice(second, ctx, rng)
            syn = hammer_bands(y, ctx.sr, replace(event, change=0.))
            pairs.append((wire, event, ref, syn))
    return replace(model, hammer_response=keep+fit_hammer_response(pairs))
