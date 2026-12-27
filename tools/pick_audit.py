"""Paired and distributional pluck checks on the steel_audit pitch split.

Use the original CC0 Meta Steel Guitar v1.0.1 archive and steel-index.json.
The assisted version receives only contact length and relative pressure.
It must not be interpreted as a prediction of either parameter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import steel_audit as sa
from notes import SteelGuitar
from notes.ears import pick_gesture
from notes.engine import RenderContext, Voice
from scipy.stats import wasserstein_distance

THRESHOLDS = (.02, .045, .08, .15, .35)
SEEDS = (907, 1931, 3479)
SR = sa.SR
CONTEXT = RenderContext(sr=SR, bpm=100.)
LEGACY = SteelGuitar()
PREPARED = SteelGuitar(attack='prepared')


def analyse(x):
    """Align the body separately from the quietest precursor.

    The first 100 ms are measured from each crossing. Evaluate the
    spectrum again from the strong anchor, without a moving quiet edge.
    """
    envelope = sa.rms(x[:SR//2].reshape(-1, 48), 1)
    crossings = np.argmax(envelope > np.array(THRESHOLDS)[:, None]*envelope.max(), axis=1)
    measures = {}
    for threshold, start in zip(THRESHOLDS, crossings, strict=True):
        attack = x[start*48:(start+100)*48]
        measures[f'first10_db_{threshold}'] = float(sa.db(sa.rms(attack[:480])/sa.rms(attack)))
        measures[f'rise_ms_{threshold}'] = int(crossings[-1]-start)
    edge = crossings[1]
    y = x[edge*48:(edge+100)*48]
    measures['peak_ms'] = float(np.argmax(abs(y))/48.)
    measures['crest_db'] = float(sa.db(np.max(abs(y))/sa.rms(y)))
    strong = crossings[-1]*48
    for name, start in [('edge', edge*48), ('strong', strong)]:
        for i, (t0, t1) in enumerate(((0, 25), (25, 100), (100, 220))):
            z = x[start+48*t0:start+48*t1]
            spectrum = abs(np.fft.rfft(z*np.hanning(len(z)), 16384))**2
            levels = np.add.reduceat(spectrum, np.rint(np.array(sa.EDGES)*16384/SR).astype(int))[:-1]
            measures[f'{name}_bands_{i}'] = sa.shape(levels).tolist()
    return measures


def variants(row, params, seed):
    pitch, string, layer = row['pitch'], row['string'], row['layer']
    for name, inst, options in [('legacy', LEGACY, {}), ('direct', PREPARED, {'pick_lead': 0.}),
                                ('automatic', PREPARED, {}), ('assisted', PREPARED, params)]:
        v = Voice(440*2**((pitch-69)/12), pitch, .42, sa.V[layer-1], {'string': string, **options})
        rng = np.random.default_rng(seed+100*pitch+10*string+layer)
        lead, wave = inst.voice_with_lead(v, CONTEXT, rng)
        n = len(lead) if lead is not None else 0
        data = np.concatenate((lead, wave)) if n else wave
        result = analyse(data)
        env = sa.rms(wave[:24000].reshape(-1, 48), 1)
        result['strong_after_grid_ms'] = int(np.argmax(env > .35*env.max()))
        result['lead_ms'] = n/48.
        yield name, result


def summarize(rows):
    ref = [r['reference'] for r in rows]
    pitch, layer = (np.array([r[k] for r in rows]) for k in ('pitch', 'layer'))
    groups = [np.flatnonzero(pitch == p) for p in np.unique(pitch)]
    draws = np.random.default_rng(998).integers(len(groups), size=(3000, len(groups)))
    counts = np.array([len(g) for g in groups])[draws].sum(1)
    baseline = {}
    summary = {}
    for name in ('legacy', 'direct', 'automatic', 'assisted'):
        out = {}
        for key in ref[0]:
            target = np.array([r[key] for r in ref])
            values = np.array([[v[name][key] for v in r['renders']] for r in rows])
            errors = abs(values-target[:, None]).reshape(len(rows), -1).mean(1)
            if name == 'legacy':
                baseline[key] = errors
            sums = np.array([(errors-baseline[key])[g].sum() for g in groups])
            ci = np.percentile(sums[draws].sum(1)/counts, [2.5, 97.5])
            metric = dict(mae=float(errors.mean()), delta95=ci.tolist())
            if target.ndim == 1:
                # Match each velocity separately, compare equal-sized samples.
                dist = [wasserstein_distance(target[layer == v], z[layer == v])
                        for v in (1, 2, 3) for z in values.T]
                metric['w1'] = float(np.mean(dist))
            out[key] = metric
        grid = [v[name]['strong_after_grid_ms'] for r in rows for v in r['renders']]
        out['strong_after_grid_ms_p50_p95'] = np.percentile(grid, [50, 95]).tolist()
        summary[name] = out
    return summary


def run(folder, dest, split):
    sa.D = folder
    with (folder/'steel-v1.0.1.zip').open('rb') as raw:
        if hashlib.file_digest(raw, 'sha256').hexdigest() != sa.DIGEST:
            raise ValueError('unexpected WAV archive')
    rows = []
    for r, x in sa.read(split):
        if (r['pitch'] in sa.TEST) != (split == 'test'):
            raise ValueError('inconsistent split')
        cue = pick_gesture(x, SR)
        # Only the assisted control sees the two scalar cue parameters.
        scores = [dict(variants(r, cue.params(), seed)) for seed in SEEDS]
        rows.append(dict(pitch=r['pitch'], string=r['string'], layer=r['layer'], truncated=cue.truncated,
                         parameters=cue.params(), reference=analyse(x), renders=scores))
        if not len(rows) % 25:
            print(len(rows), flush=True)
    keys = {(r['pitch'], r['string'], r['layer']) for r in rows}
    if len(keys) != len(rows) or len(keys) != (225 if split == 'train' else 150):
        raise ValueError('incomplete pitch split')
    stats = summarize(rows)
    dest.mkdir(parents=True, exist_ok=True)
    result = dict(seeds=SEEDS, split=split, count=len(rows), truncated=sum(r['truncated'] for r in rows),
                  stats=stats, notes=rows)
    (dest/f'{split}-pick.json').write_text(json.dumps(result, allow_nan=False))
    for label, scores in stats.items():
        print(label, {k: round(v['mae'], 3) for k, v in scores.items() if isinstance(v, dict)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--split', choices=('train', 'test'), default='train')
    args = parser.parse_args()
    run(args.source, args.dest, args.split)
