"""Calibrate changes in electric string colour across several picked notes."""
from __future__ import annotations

import numpy as np

from notes.engine.coil import OPEN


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
    i = round(sr*change)
    n = round(.04*sr)
    a, b = i-round(.01*sr), i+round(.015*sr)
    levels = np.array([np.linalg.norm(x[a-n:a]), np.linalg.norm(x[b:b+n])])
    if levels.min() < 1.e-10:
        raise ValueError("silent flank at fret change")
    return float(np.clip(20.*np.log10(levels[1]/levels[0]), -24., 6.))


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
