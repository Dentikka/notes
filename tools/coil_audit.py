"""Paired single-coil comparison on separate EGFxSet frets before the cabinet.

The two instruments use identical score controls, pickup filters and pedals.
Use --nominal to skip the frequency estimate and --checkpoint for local MERT.
Require string/fret, pedal and pluck calibration cases to be disjoint.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import ElectricGuitar, PedalDrive, SingleCoilGuitar
from notes.ears import MertEar
from notes.ears.note_profile import profile_note
from notes.engine import Voice
from notes.engine.coil import OPEN
from pedal_audit import CTX, SR, audio, features
from pedal_transfer import NAMES


def validate(cases, known, role='holdout'):
    frets = {c['fret'] for c in known}
    seen = {c[k]['sha256'] for c in known for k in ('Clean', *NAMES) if k in c}
    ids = set()
    for c in cases:
        key = c['string'], c['fret'], c['pickup']
        if c['role'] != role or c['fret'] in frets or key in ids:
            raise ValueError('repeated or previously used position')
        ids.add(key)
        if c['pitch'] != OPEN[c['string']-1]+c['fret']:
            raise ValueError('inconsistent string and fret')
        for name in ('Clean', *NAMES):
            digest = c[name]['sha256']
            if digest in seen:
                raise ValueError('repeated audio')
            seen.add(digest)


def sources(c, hz, seed, confirm=False):
    v = Voice(hz, c['pitch'], 3.2, .75, {'string': c['string']})
    pos = {'Bridge': .06, 'Middle': .17, 'Neck': .27}[c['pickup']]
    args = dict(pickup=c['pickup'].lower(), level=.30, amplified=False)
    old = ElectricGuitar(fretting=True, pickup_position=pos, pickup_width=.04, pickup_q=.7, **args)
    new = SingleCoilGuitar(**args)
    assert old.inserts() == new.inserts()
    models = [('base', old), ('coil', new)]
    if confirm:
        models.append(('damped', replace(new, fret_damping=1.)))
    return {key: g.inserts()[0].process(g.voice(v, CTX, np.random.default_rng(seed))[None], CTX)[0]
            for key, g in models}


def scores(y, target, embedding, ear):
    out = {}
    for key, (profile, edge, spectrum, level) in features(y).items():
        ref, share, specs, rms = target[key]
        sc = [np.linalg.norm(a-b)/max(1e-15, np.linalg.norm(b)) for a, b in zip(spectrum, specs, strict=True)]
        out[key] = dict(sc=float(np.mean(sc)), shape_db=float(abs(profile-ref).mean()),
                        level_db=level-rms, edge_db=edge-share)
    if ear:
        out['mert'] = float(ear.embed_audio(y[:3*SR], SR)@embedding)
    return out


def audit(cases, output, seed, nominal, ear, confirm=False):
    rows = []
    for c in cases:
        clean = audio(c['Clean'])
        hz = 440.*2**((c['pitch']-69)/12.)
        supported = False
        if not nominal:
            p = profile_note(clean[:SR], SR, hz, harmonics=8, partial_mode='tracked', analysis_window=.12)
            if p.frequency_supported:
                hz, supported = p.f0, True
        signals = sources(c, hz, seed, confirm)
        if confirm:
            np.testing.assert_array_equal(signals['coil'][:38400], signals['damped'][:38400])
        for folder, name in [('Clean', 'dry'), *NAMES.items()]:
            pedal = None if name == 'dry' else PedalDrive.preset(name)
            x = clean if pedal is None else audio(c[folder])
            row = dict(id=c['id'], stage=name, pickup=c['pickup'], pitch=c['pitch'],
                       frequency=float(hz), supported=supported, seed=seed)
            ref = features(x)
            embedding = ear.embed_audio(x[:3*SR], SR) if ear else None
            for key, signal in signals.items():
                y = signal if pedal is None else pedal.process(signal[None], CTX)[0]
                row[key] = scores(y, ref, embedding, ear)
            rows.append(row)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(c['id'], len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=271)
    parser.add_argument('--nominal', action='store_true')
    parser.add_argument('--confirm', action='store_true', help='use new frets and test the late loss option')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    known = [r for f in ('calibration', 'development') for r in json.loads((args.folder/(f+'.json')).read_text())]
    test = json.loads((args.folder/'holdout.json').read_text())
    if args.confirm:
        known.extend(test)
        cases = json.loads((args.folder/'confirm.json').read_text())
        validate(cases, known, 'confirm')
    else:
        cases = test
        validate(cases, known)
    ear = None
    if args.checkpoint:
        import torch

        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    audit(cases, args.output, args.seed, args.nominal, ear, args.confirm)
