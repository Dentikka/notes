"""Independent encoder check of two frozen reconstruction directories, offline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import numpy as np
import torch
from notes.ears import MertEar, load
from spectral_capacity import analysis_band


def compare(cases, first: Path, second: Path, output: Path, checkpoint: Path):
    torch.set_num_threads(2)
    ear = MertEar(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    sr = 44100
    for i, case in enumerate(cases):
        path = Path(case['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        start = case.get('analysis_start', 0.)
        reference = load(path, sr=sr, start=start, end=start+4.).mean(0)
        signals = {'first': load(first/f'case-{i:02d}.wav', sr=sr).mean(0),
                   'second': load(second/f'case-{i:02d}.wav', sr=sr).mean(0)}
        cutoff = case.get('analysis_highpass_hz')
        if cutoff is not None:
            reference = analysis_band(reference, sr, cutoff, case['f0_prior'])
            signals = {name: analysis_band(signal, sr, cutoff, case['f0_prior'])
                       for name, signal in signals.items()}
        row = {'id': case['id'], 'analysis_start': start, 'analysis_highpass_hz': cutoff, 'windows': {}}
        anchor = np.sqrt(np.mean(reference[4410:13230]**2))
        for label, a, b in [('early', .14, .8), ('late', 2., 3.)]:
            sl = slice(round(a*sr), round(b*sr))
            if min(len(reference), *(len(signal) for signal in signals.values())) < sl.stop:
                row['windows'][label] = None
                continue
            rms = float(np.sqrt(np.mean(reference[sl]**2)))
            if rms < anchor*10**(-45/20):
                row['windows'][label] = None
                continue
            target = ear.embed_audio(reference[sl], sr)
            row['windows'][label] = {key: float(ear.embed_audio(signal[sl], sr)@target)
                                     for key, signal in signals.items()}
        rows.append(row)
        (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(json.dumps(row), flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'first', 'second', 'output', 'checkpoint']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(json.loads(args.manifest.read_text()), args.first, args.second, args.output, args.checkpoint)
