"""Frozen-audio harmonic balance audit, separately from broadband loudness."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes.ears import load
from notes.ears.note_profile import profile_note
from notes.ears.spectral import analysis_band


def audit(cases, first: Path, second: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    sr = 22050
    rows = []
    for i, case in enumerate(cases):
        path = Path(case['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        start = case.get('analysis_start', 0.)
        signals = {'reference': load(path, sr=sr, start=start, end=start+4.).mean(0),
                   'first': load(first/f'case-{i:02d}.wav', sr=sr).mean(0),
                   'second': load(second/f'case-{i:02d}.wav', sr=sr).mean(0)}
        profiles = {name: profile_note(analysis_band(x, sr, case.get('analysis_highpass_hz'), case['f0_prior']),
                                      sr, case['f0_prior'], harmonics=8, partial_mode='tracked', analysis_window=.12)
                    for name, x in signals.items()}
        row = {'id': case['id'], 'windows': {}}
        for label, a, b in [('early', .14, .8), ('late', 2., 3.)]:
            if any(len(x) < round(b*sr) for x in signals.values()):
                row['windows'][label] = None
                continue
            data = {}
            for name, p in profiles.items():
                use = (p.time+p.onset >= a) & (p.time+p.onset <= b)
                levels = np.median(p.partial_db[use], axis=0)
                total = 10*np.log10(np.sum(10**(levels/10)))
                data[name] = {'shape_db': (levels-total).tolist(),
                              'frequency_support': float(p.pitch_tracking_valid[use].mean())}
            ref = np.array(data['reference']['shape_db'])
            for name in ['first', 'second']:
                data[name]['shape_error_db'] = (np.array(data[name]['shape_db'])-ref).tolist()
            row['windows'][label] = data
        rows.append(row)
        (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(json.dumps(row), flush=True)


if __name__ == '__notes__':
    from notes import Note, Rest, SingleCoilGuitar, Song, Track

    phrase = Note('E3', 1.35).param(string=4) + Note('B3', 1.35).param(string=2) + Rest(.3)
    neck = SingleCoilGuitar(pickup='neck', amplified=False)
    bridge = SingleCoilGuitar(pickup='bridge', amplified=False)
    song = Song(Track('neck', neck)(phrase), Track('bridge', bridge)(phrase),
                title='Neck and bridge harmonics', bpm=70, loudness=-22.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'first', 'second', 'output']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(json.loads(args.manifest.read_text()), args.first, args.second, args.output)
