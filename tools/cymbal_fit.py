"""Calibrate broad energy bands of a procedural cymbal on isolated hits.

Each band contains a short impact, a diffuse body and longer resonant
motion. Fit scalar gains and loss rates on the calibration split only.
Inputs are single-hit files with SHA-256 digests, never music tracks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes.ears import load
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt, welch

SR = 44100
EDGES = (135, 220, 430, 800, 1400, 2400, 4000, 6800, 11000, 16500, 20500)
BREAKS = (0., .015, .032, .065, .10, .16, .25, .38, .56, .8, 1.1, 1.5, 2., 2.65, 3.5, 4.5)
# Attack lifetime, body rise and late ring rise in seconds.
STAGES = {'ride': (.022, .006, .06), 'ride_bell': (.024, .004, .032),
          'crash': (.034, .065, .11), 'china': (.028, .023, .06)}


def read(row):
    path = Path(row['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError(f'wrong input hash for {path.name}')
    return load(path, sr=SR).mean(0)


def highpass(x):
    return sosfilt(butter(3, 120., fs=SR, btype='highpass', output='sos'), x)


def align(x):
    if not len(x) or not np.isfinite(x).all() or abs(x).max() < 1e-8:
        raise ValueError('silent or invalid audio')
    start = int(np.flatnonzero(abs(x) > .05*abs(x).max())[0])
    return x[start:]


def observe(x):
    y = highpass(align(x))
    anchor = np.mean(y[:round(.08*SR)]**2)
    if len(y) < round(SR*BREAKS[-1]):
        raise ValueError('short calibration hit')
    levels = []
    for a, b in zip(BREAKS[:-1], BREAKS[1:], strict=True):
        seg = y[round(a*SR):round(b*SR)]
        n = min(len(seg), 4096)
        freq, power = welch(seg, SR, nperseg=n, noverlap=3*n//4)
        band = np.add.reduceat(power, np.searchsorted(freq, EDGES))[:-1]*freq[1]
        levels.append(10*np.log10(1.e-14+band/anchor))
    return np.array(levels)


def solve(art, hits):
    vel = np.array([c['velocity'] for c in hits])[:, None, None]
    mix = np.clip((vel-.06)/.77, 0., 1.)
    obs = np.array([observe(read(c)) for c in hits])
    a, b = np.array(BREAKS[:-1]), np.array(BREAKS[1:])
    t = a[:, None]+(b-a)[:, None]*(np.arange(20)+.5)/20
    click, bloom, late = STAGES[art]
    hit = np.exp(-2.*t/click)
    body = (-np.expm1(-t/bloom))**2
    tail = (-np.expm1(-t/late))**2
    table = []
    for i, low in enumerate(EDGES[:-1]):
        target = obs[:, :, i]
        y = 10.*np.log10(1.e-6+10.**(target/10.))
        # Allow lower components to linger. Bounds are on dB loss per second.
        minimum = 1.5 if low < 800 else 3.
        typical = 4.+.0019*low

        def residual(p, target=target, typical=typical, y=y):
            first, last = p[:3], p[3:6]
            amplitude = 10.**((first+(last-first)*mix)/10.)
            fast, slow = p[-2]+p[-1], p[-1]
            curves = np.stack((hit, body*10.**(-t*fast/10.), tail*10.**(-t*slow/10.))).mean(-1)
            pred = 10.*np.log10(1.e-6+(amplitude[:, 0]@curves))
            dynamic = np.clip(.85+target/110., .15, .95)
            prior = np.r_[.16*(last-first), .06*(p[-2]-25.), .16*(p[-1]-typical)]
            return np.r_[((pred-y)*dynamic).ravel(), prior]

        p = np.clip(np.median(target[:,:3]), -36., 0.)
        x = [p, p, p-10.]*2+[25., typical]
        result = least_squares(residual, x, bounds=([-74.]*6+[1., minimum], [12.]*6+[230., 100.]),
                               loss='soft_l1', f_scale=2., max_nfev=120, x_scale='jac')
        table.append(np.round(result.x, 2).tolist())
    return table


def fit(rows):
    if len({c['sha256'] for c in rows}) != len(rows) or any(c['role'] != 'fit' for c in rows):
        raise ValueError('unique calibration hits required')
    tables = {}
    for art in STAGES:
        hits = [r for r in rows if r['art'] == art]
        if len(hits) < 3 or len({c['velocity'] for c in hits}) < 3:
            raise ValueError(f'insufficient calibration layers for {art}')
        tables[art] = solve(art, hits)
        print(art, len(hits), flush=True)
    return dict(training=[c['sha256'] for c in rows], edges=EDGES, stages=STAGES, tables=tables)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = fit(json.loads(args.manifest.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
