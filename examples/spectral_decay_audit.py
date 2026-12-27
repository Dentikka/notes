"""Local partial decay on frozen references and sources, with reliability guards.

Windows use the original clip clock. T60 is a local extrapolation; rejected
slopes remain visible and are never exported as physical string parameters.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from notes.ears import load
from notes.ears.note_profile import partial_decays, profile_note
from notes.ears.spectral import analysis_band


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
    return rows


def propose(cases, rows, baseline_label: str):
    """Bounded per-note initializer, conditional on early reference/source slopes.

    Only H1-H5 with reliable decays in both signals are changed. This does not
    identify physical mode T60s; the output must be rendered and checked later.
    """
    result = []
    for case, row in zip(cases, rows, strict=True):
        if case['id'] != row['id']:
            raise ValueError('decay rows and cases must have identical order')
        spec = copy.deepcopy(case['baselines'][baseline_label])
        if spec['type'] != 'bass_guitar' or any(x != 1 for x in spec.get('partial_t60_scales', [])):
            raise ValueError('proposal needs bass_guitar with unchanged modal losses')
        data = row['windows']['early']
        scales = [1.]*5
        if all(data[name] is not None and data[name]['frequency_support'] >= .95
               for name in ['reference', 'source']):
            for h, (a, b) in enumerate(zip(data['reference']['partials'][:5],
                                           data['source']['partials'][:5], strict=True)):
                if a['reliable'] and b['reliable']:
                    scales[h] = float(np.clip(b['decay_db_per_second']/a['decay_db_per_second'], .25, 8.))
        spec['partial_t60_scales'] = scales
        item = copy.deepcopy(case)
        item['baselines'] = {'modal_proposal': spec}
        result.append(item)
    return result


if __name__ == '__notes__':
    from notes import CoilResponse, Note, Rest, SingleCoilGuitar, Song, Track

    phrase = Note('A2', 3., .78).param(string=5) + Rest(.5)
    short = SingleCoilGuitar(amplified=False, fret_damping=1.)
    long = SingleCoilGuitar(amplified=False, fret_damping=1., response=CoilResponse.preset('fsbs', secondary=1.))
    song = Song(Track('normal', short)(phrase), Track('long', long)(phrase),
                bpm=60, title='Two string decays', loudness=-22.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'source', 'output']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--propose-from', help='baseline label matching the supplied frozen source WAVs')
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())
    rows = audit(cases, args.source, args.output)
    if args.propose_from:
        proposal = propose(cases, rows, args.propose_from)
        (args.output/'proposal.json').write_text(json.dumps(proposal, indent=2, allow_nan=False)+'\n')
