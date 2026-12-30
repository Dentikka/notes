"""Calibrate changes in electric string colour across several picked notes."""
from __future__ import annotations

import numpy as np

from notes.engine.coil import OPEN
from notes.engine.steel_link import fret_windows


def _sustain_levels(audio, sr, hz):
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < round(2.2*sr) or not np.isfinite(x).all():
        raise ValueError("need 2.2 s of aligned, finite mono DI")
    half = round(.1*sr)
    nfft = 1 << (round(.3*sr)-1).bit_length()
    bins = np.fft.rfftfreq(nfft, 1./sr)
    window = np.hanning(2*half)
    rows = []
    for t in (.2, .5, .9, 1.3, 1.7, 2.1):
        i = round(t*sr)
        p = abs(np.fft.rfft(x[i-half:i+half]*window, nfft))**2
        if p.sum() < 1.e-12:
            raise ValueError("silent analysis frame")
        energy = [p[abs(bins-j*hz) < min(.4*hz, 14+.015*j*hz)].sum() for j in range(1, 7)]
        rows.append([*energy, p.sum()])
    return 10*np.log10(1.e-12+np.array(rows)[:, :6]/rows[0][-1])


def fit_electric_losses(notes, sr):
    """Estimate extra losses for dual_pick from paired sustained DI.

    Use (string, fret, reference, synthetic) rows at matching pickup, pitch
    and velocity. Ignore unsupported partials and late noise-floor frames.
    Take the median across repeats for each position independently.
    """
    if type(sr) is not int or sr < 24000:
        raise ValueError("expected sample rate of at least 24000 Hz")
    groups = {}
    elapsed = np.array([.3, .7, 1.1, 1.5, 1.9])
    for wire, fret, ref, syn in notes:
        if type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int or not 0 <= fret <= 24:
            raise ValueError("expected string 1..6 and fret 0..24")
        hz = 440.*2**((OPEN[wire-1]+fret-69)/12.)
        a, b = (_sustain_levels(x, sr, hz) for x in (ref, syn))
        keep = (np.minimum(a[0], b[0]) > -35.) & (np.minimum(a[1:], b[1:]) > -54.)
        residual = (b[1:]-b[0])-(a[1:]-a[0])
        parts = groups.setdefault((wire, fret), [[] for _ in range(6)])
        for k in range(6):
            valid = keep[:, k]
            if valid.sum() >= 2:
                dt = elapsed[valid]
                parts[k].append(dt @ residual[valid, k]/(dt @ dt + .4))
    if not groups:
        raise ValueError("no notes")
    rows = []
    for (wire, fret), parts in sorted(groups.items()):
        rates = [np.median(part) if part else 0. for part in parts]
        rows.append((wire, fret, *map(float, np.clip(rates, -8., 14.).round(3))))
    return tuple(rows)


def fit_fret_level(audio, sr, change):
    """Return a linked note's fret_level_db from an isolated DI transition.

    Measure 40 ms on each side, skipping the initial finger transient.
    This sets a target at the string, before pickup loading and effects.
    """
    x = np.asarray(audio, dtype=float)
    if (type(sr) is not int or sr < 8000 or x.ndim != 1 or not np.isfinite(x).all()
            or isinstance(change, bool) or not isinstance(change, (float, int))
            or not .05 <= change <= len(x)/sr-.055):
        raise ValueError("expected finite mono DI with 50 ms before and 55 ms after the change")
    before, after = fret_windows(sr, round(sr*change))
    if before.start < 0 or after.stop > len(x):
        raise ValueError("incomplete flanks at fret change")
    levels = np.array([np.linalg.norm(x[before]), np.linalg.norm(x[after])])
    if levels.min() < 1.e-10:
        raise ValueError("silent flank at fret change")
    return float(np.clip(20.*np.log10(levels[1]/levels[0]), -24., 6.))


def fit_fret_dynamics(transitions):
    """Fit rock guitar legato from (string, old pitch, new pitch, level dB).

    Use fit_fret_level on isolated DI transitions. Repeated positions have
    one vote. Shrink individual string offsets towards the global intercept
    and limit the influence of abrupt mutes with Huber weights.
    """
    from notes.rock import FretDynamics

    groups = ({}, {})
    for wire, old, new, db in transitions:
        if (type(wire) is not int or not 1 <= wire <= 6 or type(old) is not int or type(new) is not int
                or not OPEN[wire-1] <= min(old, new) < max(old, new) <= OPEN[wire-1]+24
                or type(db) not in (int, float) or not -24 <= db <= 6):
            raise ValueError("invalid string, fret change or dB level")
        groups[int(new < old)].setdefault((wire, old, new), []).append(db)

    def fit(group):
        if len(group) < 6:
            raise ValueError("need six distinct transitions in each direction")
        design, target = [], []
        for (wire, old, new), values in sorted(group.items()):
            fret = min(20, new-OPEN[wire-1])
            design.append([1., *np.eye(6)[wire-1], (fret-9.)/6., min(3, abs(new-old))-2.])
            target.append(np.median(values))
        x, y = np.array(design), np.array(target)
        penalty = np.diag([0., *([4.]*6), 2., 6.])
        weights = np.ones(len(group))
        for _ in range(10):
            coef = np.linalg.solve((x.T*weights)@x+penalty, (x.T*weights)@y)
            weights = np.minimum(1., 1.5/np.maximum(abs(x@coef-y), 1.e-9))
        return tuple(map(float, np.r_[coef[0]+coef[1:7], coef[7:]]))

    return FretDynamics(*(fit(g) for g in groups))


def _levels(audio, sr, hz):
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < round(.33*sr) or not np.isfinite(x).all():
        raise ValueError("expected at least 330 ms of finite mono DI")
    nfft = 1 << (round(.28*sr)-1).bit_length()
    freq = np.fft.rfftfreq(nfft, 1./sr)
    rows = []
    for start in (.015, .105, .260):
        i = round(sr*start)
        frame = x[i:round(sr*(start+.07))]
        power = abs(np.fft.rfft(frame*np.hanning(len(frame)), nfft))**2
        if power.sum() <= 1.e-16:
            raise ValueError("silent analysis window")
        bands = [power[abs(freq-h*hz) < min(.46*hz, 39.+.015*h*hz)].sum() for h in range(1, 11)]
        rows.append(np.maximum(-48., 10*np.log10(1.e-10+np.array(bands)/power.sum())))
    return np.array(rows)


def _treble(audio, sr):
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < round(.44*sr) or not np.isfinite(x).all():
        raise ValueError("expected at least 440 ms of finite mono DI")
    values = []
    for start in (.015, .105, .260, .370):
        frame = x[round(sr*start):round(sr*(start+.07))]
        power = abs(np.fft.rfft(frame*np.hanning(len(frame))))**2
        if power.sum() <= 1.e-16:
            raise ValueError("silent analysis window")
        hz = np.fft.rfftfreq(len(frame), 1./sr)
        ratio = power[(hz >= 2400) & (hz <= 5500)].sum()/power.sum()
        values.append(10*np.log10(max(1.e-6, ratio)))
    return np.array(values)


def fit_pick_treble(notes, sr):
    """Estimate 2.4–5.5 kHz shelf motion from paired clean DI plucks.

    Each item is (string, fret, aligned reference, aligned synthesis).
    Calibrate after setting pickup and harmonic envelopes, before drive.
    """
    if type(sr) is not int or sr < 24000:
        raise ValueError("expected sample rate of at least 24000 Hz")
    wires = [{} for _ in OPEN]
    for wire, fret, ref, syn in notes:
        if type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int or not 0 <= fret <= 24:
            raise ValueError("expected string 1..6 and fret 0..24")
        wires[wire-1].setdefault(fret, []).append(_treble(ref, sr)-_treble(syn, sr))
    if not any(wires):
        raise ValueError("no picked notes")
    result = []
    for wire in wires:
        if not wire:
            result.append(())
            continue
        if len(wire) < 3:
            raise ValueError("need three distinct frets per calibrated string")
        residual = np.array([np.median(takes, axis=0) for takes in wire.values()])
        agreement = abs(np.mean(np.sign(residual), axis=0))
        db = np.clip(.85*agreement*np.median(residual, axis=0), -12., 6.)
        result.append(tuple(map(float, db.round(3))))
    return tuple(result)


def fit_pickup_balance(notes, sr):
    """Estimate sustained relative H1–H10 gains for a fixed pickup setting.

    Pass (string, fret, recorded DI, synthesized DI) pairs aligned to the
    pluck, at matching velocity. Supply at least three frets per string.
    Preserve the strike envelope and use only the two post-attack windows.
    """
    if type(sr) is not int or sr < 24000:
        raise ValueError("expected sample rate of at least 24000 Hz")
    groups = [{} for _ in OPEN]
    for wire, fret, ref, syn in notes:
        if type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int or not 0 <= fret <= 24:
            raise ValueError("expected string 1..6 and fret 0..24")
        hz = 440.*2**((OPEN[wire-1]+fret-69)/12.)
        a, b = (_levels(x, sr, hz)[1:] for x in (ref, syn))
        residual = (a-b).mean(axis=0)
        residual[hz*np.arange(1, 11) > .45*sr] = 0.
        groups[wire-1].setdefault(fret, []).append(residual)
    if not any(groups):
        raise ValueError("no notes")
    result = []
    for group in groups:
        if not group:
            result.append(())
            continue
        if len(group) < 3:
            raise ValueError("need three distinct frets per string")
        error = np.array([np.median(takes, axis=0) for takes in group.values()])
        db = np.clip(.85*np.median(error, axis=0), -10., 10.)
        result.append(tuple(map(float, db.round(3))))
    return tuple(result)


def fit_pick_envelopes(notes, sr):
    """Return six dual_pick tables from (string, fret, reference, synthetic) pairs.

    Supply clean DI aligned at the pluck, before distortion. Use at least
    three distinct frets per measured string. Repeated takes share a vote.
    Corrections fade out after the measured sustain. No audio or phase is kept.
    """
    if type(sr) is not int or sr < 24000:
        raise ValueError("expected sample rate of at least 24000 Hz")
    by_wire = [{} for _ in OPEN]
    for wire, fret, ref, syn in notes:
        if type(wire) is not int or not 1 <= wire <= 6 or type(fret) is not int or not 0 <= fret <= 24:
            raise ValueError("expected string 1..6 and fret 0..24")
        hz = 440.*2**((OPEN[wire-1]+fret-69)/12.)
        error = _levels(ref, sr, hz)-_levels(syn, sr, hz)
        error[:, np.arange(1, 11)*hz > .45*sr] = 0.
        by_wire[wire-1].setdefault(fret, []).append(error)
    if not any(by_wire):
        raise ValueError("no picked notes")
    result = []
    for frets in by_wire:
        if not frets:
            result.append(())
            continue
        if len(frets) < 3:
            raise ValueError("need three distinct frets per calibrated string")
        residual = np.array([np.median(takes, axis=0) for takes in frets.values()])
        # Shrink unstable corrections where the sign changes across frets.
        agreement = abs(np.mean(np.sign(residual), axis=0))
        db = np.clip(.75*agreement*np.median(residual, axis=0), -6., 6.)
        rows = [(t, *row.tolist()) for t, row in zip((.050, .140, .295), 10**(db/20.), strict=True)]
        rows.append((.6, *([1.]*10)))
        result.append(tuple(rows))
    return tuple(result)
