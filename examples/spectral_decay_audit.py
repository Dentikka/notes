"""Local partial decay on frozen references and sources, with reliability guards.

Windows use the original clip clock. T60 is a local extrapolation; rejected
slopes remain visible and are never exported as physical string parameters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from notes.ears import load
from notes.ears.note_profile import partial_decays, profile_note
from spectral_capacity import analysis_band


def audit(cases, source: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    sr = 22050
    rows = []
    for i, case in enumerate(cases):
        path = Path(case['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
            raise ValueError(f"reference hash mismatch: {case['id']}")
        start = case.get('analysis_start', 0.)
        signals = {'reference': load(path, sr=sr, start=start, end=start+4.).mean(0),
                   'source': load(source/f'case-{i:02d}.wav', sr=sr).mean(0)}
        row = {'id': case['id'], 'windows': {}}
        profiles = {name: profile_note(analysis_band(x, sr, case.get('analysis_highpass_hz'), case['f0_prior']),
                                      sr, case['f0_prior'], harmonics=8, partial_mode='tracked', analysis_window=.12)
                    for name, x in signals.items()}
        for label, a, b in [('early', .2, .8), ('middle', 1.2, 1.8), ('late', 2., 3.)]:
            data = {}
            for name, p in profiles.items():
                if len(signals[name]) < round(b*sr) or a < p.onset or b-p.onset > p.time[-1]:
                    data[name] = None
                    continue
                use = (p.time+p.onset >= a) & (p.time+p.onset <= b)
                estimates = partial_decays(p, start=a-p.onset, end=b-p.onset)
                data[name] = {'profile_onset': p.onset,
                              'frequency_support': float(np.mean(p.pitch_tracking_valid[use])),
                              'partials': [asdict(item) for item in estimates]}
            row['windows'][label] = data
        rows.append(row)
        (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(case['id'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'source', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(json.loads(args.manifest.read_text()), args.source, args.output)
