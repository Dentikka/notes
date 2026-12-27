"""Compare single cymbal strikes to disjoint real takes at native event timing.

The old engine has two cymbal voices. Use its ride for both ride regions
and its crash for both splashy sounds. Include a second control whose decay
is set from the training hits. No reference tuning or duration is fitted to
individual evaluation hits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from cymbal_fit import SR, align, highpass, read
from notes import RockKit
from notes.ears import MertEar
from notes.engine import RenderContext, Voice
from notes.ir import GM_DRUMS
from scipy.signal import welch

MODES = ('legacy', 'timed', 'bronze')
CTX = RenderContext(SR, 60)


def synth(c, mode, decay, seed):
    name = c['art']
    if mode != 'bronze':
        name = {'ride_bell': 'ride', 'china': 'crash'}.get(name, name)
    v = Voice(440., GM_DRUMS[name], .1, c['velocity'], {})
    kit = RockKit(cymbal_model='bronze' if mode == 'bronze' else 'legacy',
                  decay=decay if mode == 'timed' else 1.)
    return kit.voice(v, CTX, np.random.default_rng(seed))


def times(x):
    p = np.cumsum(x*x)
    return np.searchsorted(p, p[-1]*np.array([.5, .95, .99]))*1000./SR


def spectrum(x):
    f, p = welch(x, SR, nperseg=4096, noverlap=3072)
    if p.sum() < 1.e-20:
        raise ValueError('silent spectrum interval')
    indices = np.searchsorted(f, np.geomspace(150., 18000., 25))
    shape = np.add.reduceat(p, indices)[:-1]/p.sum()
    return dict(shape=10.*np.log10(np.maximum(1.e-6, shape)), centroid=float(f@p/p.sum()),
                top18=float(100.*np.partition(p, -18)[-18:].sum()/p.sum()))


def features(x, ear):
    raw = align(x)
    y = highpass(raw)
    # Keep full durations for energy-percentile metrics. A common 3 s
    # window, zero padded only at the end, is used for all other comparisons.
    seg = np.zeros(3*SR)
    n = min(len(y), len(seg))
    seg[:n] = y[:n]
    seg /= np.sqrt(np.mean(seg[:round(.08*SR)]**2))
    env = 10.*np.log10(1.e-14+np.mean(seg.reshape(-1, SR//100)**2, axis=1))
    return dict(raw=times(raw), filtered=times(y), envelope=env, peak=10.*np.argmax(env),
                attack=spectrum(seg[:round(.18*SR)]), ring=spectrum(seg[round(.25*SR):round(.8*SR)]),
                vector=None if ear is None else ear.embed_audio(seg, SR))


def score(y, ref):
    target = np.maximum(ref['envelope'], -60.)
    candidate = np.maximum(y['envelope'], -60.)
    keep = np.maximum(target, candidate) > -50.
    out = dict(envelope_db=float(abs(target-candidate)[keep].mean()), peak_ms=float(abs(y['peak']-ref['peak'])))
    for kind in ('raw', 'filtered'):
        for index, percent in enumerate((50, 95, 99)):
            out[f'{kind}{percent}_ms'] = float(abs(y[kind][index]-ref[kind][index]))
    for window in ('attack', 'ring'):
        a, b = y[window], ref[window]
        out[window+'_db'] = float(abs(a['shape']-b['shape']).mean())
        out[window+'_centroid'] = abs(a['centroid']-b['centroid'])
        out[window+'_top18'] = abs(a['top18']-b['top18'])
    if y['vector'] is not None:
        out['mert'] = float(y['vector']@ref['vector'])
    return out


def evaluate(rows, protocol, role, output, ear, seed):
    training = set(protocol['training'])
    if {r['sha256'] for r in rows if r['role'] == 'fit'} != training:
        raise ValueError('wrong calibration manifest')
    if len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('repeated reference')
    results = []
    for c in rows:
        if c['role'] != role:
            continue
        if c['sha256'] in training:
            raise ValueError('calibration recording leaked into check')
        ref = features(read(c), ear)
        ident = c['id']
        record = dict(id=ident, role=role, art=c['art'], velocity=c['velocity'], seed=seed,
                      times=ref['filtered'].tolist(), raw=ref['raw'].tolist())
        for mode in MODES:
            decay = protocol['decay'][c['art']]
            y = features(synth(c, mode, decay, seed), ear)
            record[mode] = score(y, ref)
            record[mode]['times'] = y['filtered'].tolist()
        results.append(record)
        output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
        print(role, len(results), ident, flush=True)
    if not results:
        raise ValueError('empty audit split')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('role', choices=('check', 'cross', 'transfer'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=271)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    settings = json.loads((args.folder/'protocol.json').read_text())
    cases = json.loads((args.folder/'hits.json').read_text())
    ear = None
    if args.checkpoint:
        import torch
        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    evaluate(cases, settings, args.role, args.output, ear, args.seed)
