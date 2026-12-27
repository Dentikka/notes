"""Calibrate and test within-stroke dynamics on isolated Good-sounds notes.

Manifests have path, sha256, pitch (MIDI), instrument, id and direction
(up, down or steady). Each instrument has one shared level curve per
direction. Never infer the performance curve from a held-out test note.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import Cello, Violin
from notes.ears import MertEar, load
from notes.engine import RenderContext, Voice, build_instrument
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt, stft

SR = 22050
AXIS = np.linspace(.08, .92, 7)
HARMONICS = 16
INSTRUMENTS = {'violin': Violin, 'cello': Cello}


def filter_note(x, prior):
    return sosfiltfilt(butter(3, max(50., .6*prior), fs=SR, btype='highpass', output='sos'), x)


def interval(x, direction):
    """Sustained section only. Exclude room decay and bow-start transients."""
    frames = x[:len(x)//441*441].reshape(-1, 441)
    if len(frames) < 50 or abs(x).max() < 1e-8 or not np.isfinite(x).all():
        raise ValueError('missing or invalid sustained sound')
    level = gaussian_filter1d(10*np.log10(1e-14+np.mean(frames**2, axis=1)), 2.)
    level -= level.max()
    above = np.flatnonzero(level > -25.)
    lo, hi = int(above[0]), int(above[-1])
    peak = int(np.argmax(level))
    if direction == 'up':
        lo += 4
        hi = min(hi-4, max(lo+16, peak+3))
    elif direction == 'down':
        lo = max(lo+5, min(lo+25, peak-2))
        end = np.flatnonzero(level[lo+16:] < -21.)
        hi = min(hi-3, lo+16+int(end[0]) if len(end) else hi-3)
    elif direction == 'steady':
        lo += 13
        hi -= 17
    else:
        raise ValueError('unknown bow direction')
    return lo*441, hi*441


def frames(x):
    half = round(.08*SR)
    centers = np.round(AXIS*len(x)).astype(int)
    if centers[0] < half or centers[-1]+half > len(x):
        raise ValueError('at least one full second required')
    return np.stack([x[c-half:c+half] for c in centers])


def spectrum(parts):
    hz = np.fft.rfftfreq(16384, 1/SR)
    power = abs(np.fft.rfft(parts*np.hanning(parts.shape[1]), 16384, axis=1))**2
    return hz, power


def tuning(x, prior):
    """One common pitch for all variants of a strike. No reference FM."""
    hz, power = spectrum(frames(x))
    grid = prior*2**(np.arange(-90., 91., 2.)/1200)
    frequencies = np.arange(1, 9)[:, None]*grid
    supported = []
    for p in power:
        evidence = np.sqrt(np.interp(frequencies, hz, p)).sum(0)
        index = int(np.argmax(evidence))
        f = grid[index]
        harmonic = (hz > .65*f) & (np.abs(hz/f-np.rint(hz/f)) < .20)
        if 0 < index < len(grid)-1 and p[harmonic].sum() > .5*p.sum():
            supported.append(float(f))
    return (float(np.median(supported)) if supported else prior), len(supported)


def features(x, freq):
    """Levels, brightness, energy between harmonic bands and harmonic shape."""
    windows = frames(x)
    hz, power = spectrum(windows)
    r = hz/freq
    body = (r > .5) & (hz < 9500.)
    between = body & (abs(r-np.rint(r)) > .24)
    levels = 10*np.log10(np.mean(windows**2, axis=1)+1e-16)
    upper = 10*np.log10(1e-12+power[:, hz > 3000].sum(1)/power.sum(1))
    noise = 10*np.log10(1e-12+power[:, between].sum(1)/power[:, body].sum(1))
    h = np.column_stack([power[:, abs(r-k) < .24].sum(1) for k in range(1, HARMONICS+1)])
    h = 10*np.log10(np.maximum(1e-6, h/h.sum(axis=1, keepdims=True)))
    return levels, upper, noise, h


def read(cases):
    seen = set()
    for c in cases:
        path = Path(c['path'])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != c['sha256'] or digest in seen:
            raise ValueError(f'wrong or duplicate input {path.name}')
        seen.add(digest)
        prior = 442.*2**((c['pitch']-69)/12)
        x = filter_note(load(path, sr=SR).mean(0), prior)
        lo, hi = interval(x, c['direction'])
        w = x[lo:hi]
        row = dict(id=c['id'], instrument=c['instrument'], pitch=c['pitch'],
                   direction=c['direction'], start=lo/SR, end=hi/SR, prior=prior)
        if len(w) < SR:
            row['reject'] = 'short stroke'
        else:
            row['hz'], row['support'] = tuning(w, prior)
            if row['support'] < 5:
                row['reject'] = 'unsupported pitch'
        yield row, w


def voice(inst, row, count, profile=()):
    # Compare held portions on both sides. Hold the starting control through
    # a synthetic lead-in and preserve the time axis of the analysis region.
    pre = round(.40*SR)
    duration = (pre+count)/SR
    points = tuple(((pre+at*count)/(pre+count), db) for at, db in profile)
    v = Voice(row['hz'], row['pitch'], duration, .65, {'bow_dynamics': points})
    y = inst.voice(v, RenderContext(2*SR, 60), np.random.default_rng(271))
    w = filter_note(resample_poly(y, 1, 2), row['prior'])
    return w[pre:pre+count]


def fit(cases, output):
    levels = defaultdict(list)
    corrections = defaultdict(list)
    ratings = []
    for row, x in read(cases):
        ratings.append(row)
        if 'reject' in row:
            continue
        name, direction = row['instrument'], row['direction']
        f = row['hz']
        level, _, _, h = features(x, f)
        row['level'] = level.tolist()
        # One median curve per direction, anchored to the loud end at +10 dB.
        levels[name, direction].append(level-level.max())
        y = voice(INSTRUMENTS[name](), row, len(x))
        original = features(y, f)[-1]
        db = np.median(h-original, 0)
        db[np.arange(1, HARMONICS+1)*f > 9000] = 0.
        corrections[name, row['pitch']].append(db)
    specs = {}
    for name, cls in INSTRUMENTS.items():
        profiles = {'steady': []}
        for direction in ('up', 'down'):
            db = np.median(levels[name, direction], 0)
            db = np.clip(db-db.max()+10., -30., 10.)
            profiles[direction] = list(zip(AXIS.tolist(), db.tolist(), strict=True))
        anchors = []
        for (source, pitch), diffs in corrections.items():
            if name == source:
                db = .7*np.clip(np.median(diffs, axis=0), -16., 16.)
                anchors.append([pitch, .65, *db.tolist()])
        specs[name] = dict(profiles=profiles, instrument=cls(bow_response=anchors).to_spec())
        print(name, len(anchors), profiles)
    output.write_text(json.dumps(specs, indent=2, allow_nan=False)+'\n')
    output.with_suffix('.fit.json').write_text(json.dumps(ratings, indent=2, allow_nan=False)+'\n')


def metrics(source, target, keep, direction):
    def contrast(x):
        diff = x[-2:].mean(axis=0)-x[:2].mean(axis=0)
        return -diff if direction == 'down' else diff

    def summary(data):
        level, upper, noise, harmonics = data
        axis = np.log2(np.arange(1, HARMONICS+1)[keep])
        slope = np.polyfit(axis, contrast(harmonics[:, keep]), 1)[0]
        return dict(level=float(contrast(level)), high=float(contrast(upper)),
                    residual=float(contrast(noise)), tilt=float(slope))

    ref, syn = summary(target), summary(source)
    result = {k: abs(v-syn[k]) for k, v in ref.items()}
    y, x = source[0], target[0]
    result['envelope'] = float(abs((x-x.mean())-(y-y.mean())).mean())
    result['shape'] = float(abs(source[-1][:, keep]-target[-1][:, keep]).mean())
    result['high_abs'] = float(abs(source[1]-target[1]).mean())
    result['residual_abs'] = float(abs(source[2]-target[2]).mean())
    return result, ref, syn


def evaluate(cases, specs, output, ear=None, *, cello_friction=False):
    rows = []
    for row, x in read(cases):
        rows.append(row)
        name, key, direction = row['instrument'], row['pitch'], row['direction']
        profile = specs[name]['profiles'][direction]
        calibrated = build_instrument(specs[name]['instrument'])
        if any(a[0] == key for a in calibrated.bow_response):
            raise ValueError('a held-out key overlaps the calibration')
        if 'reject' in row:
            continue
        f = row['hz']
        target = features(x, f)
        keep = (target[-1].mean(0) > -40.) & (np.arange(1, HARMONICS+1)*f < 8800.)
        row['partials'] = int(keep.sum())
        if row['partials'] < 3:
            row['reject'] = 'fewer than three supported harmonics'
            continue
        reference = ear.embed_audio(x, SR) if ear else None
        amplitude = np.linalg.norm(x)
        spectrum = abs(stft(x, SR, nperseg=2048)[2])
        base = INSTRUMENTS[name]()
        gain = dict(bow_tilt=0., bow_noise_response=0.)
        modes = [('plain', base, ()), ('level', replace(base, **gain), profile), ('responsive', base, profile),
                 ('voiced_level', replace(calibrated, **gain), profile), ('voiced', calibrated, profile)]
        if cello_friction and name == 'cello':
            # Keep the noise near the instrument body instead of raising
            # broadband hiss when the bow becomes quiet.
            filtered = replace(base, bow_noise=.075, bow_noise_highpass=280., bow_noise_lowpass=1500.)
            modes.extend([('filtered_level', replace(filtered, **gain), profile), ('filtered', filtered, profile)])
        for label, inst, path in modes:
            y = voice(inst, row, len(x), path)
            y *= amplitude/np.linalg.norm(y)
            errors, row['target'], model = metrics(features(y, f), target, keep, direction)
            sc = np.linalg.norm(abs(stft(y, SR, nperseg=2048)[2])-spectrum)/np.linalg.norm(spectrum)
            row[label] = dict(errors=errors, prediction=model, sc=float(sc))
            if ear and label != 'voiced_level':
                row[label]['mert'] = float(ear.embed_audio(y, SR)@reference)
        print(name, key, direction, row['partials'], round(row['target']['level'], 1), flush=True)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('profiles', type=Path)
    parser.add_argument('--evaluate', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--cello-friction', action='store_true', help='include two band-limited cello noise controls')
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())
    if not args.evaluate:
        fit(cases, args.profiles)
    else:
        ear = None
        if args.checkpoint:
            import torch

            torch.set_num_threads(2)
            ear = MertEar(args.checkpoint)
        evaluate(cases, json.loads(args.profiles.read_text()), args.evaluate, ear, cello_friction=args.cello_friction)
