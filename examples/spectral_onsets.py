"""Audit energy-rise candidates; plots require review, not physical onset labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes.ears import load


def audit(cases, output: Path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    sr = 44100
    rows = []
    aligned = []
    fig, axes = plt.subplots(len(cases), 1, figsize=(12, 2*len(cases)), squeeze=False)
    for case, ax in zip(cases, axes[:, 0], strict=True):
        path = Path(case['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        x = load(path, sr=sr, end=1.).mean(0)
        step = round(.005*sr)
        level = np.array([np.sqrt(np.mean(x[i:i+step]**2)) for i in range(0, len(x)-step, step)])
        threshold = .1*level.max()
        crossing = float(np.flatnonzero(level >= threshold)[0]*step/sr)
        start = max(0., crossing-.01)
        rows.append({'id': case['id'], 'threshold': float(threshold), 'energy_crossing': crossing,
                     'candidate_analysis_start': start, 'peak_RMS': float(level.max()),
                     'first_RMS': float(level[0]), 'scope': '10% first-second peak energy, not contact time'})
        aligned.append({**case, 'analysis_start': start})
        ax.plot(np.arange(len(level))*step/sr, level)
        ax.axhline(threshold, color='gray')
        ax.axvline(start, color='red')
        ax.set(title=case['id'], xlabel='seconds in existing clip', ylabel='RMS')
    fig.tight_layout()
    fig.savefig(output/'onsets.png', dpi=120)
    plt.close(fig)
    (output/'audit.json').write_text(json.dumps(rows, indent=2)+'\n')
    (output/'candidates.json').write_text(json.dumps(aligned, indent=2)+'\n')
    return rows


if __name__ == '__notes__':
    from notes import Note, Piano, Song, Track, cat

    touch = cat(*(Note('D4', 1.5, v) for v in (.35, .5, .68, .84)))
    song = Song(Track('piano', Piano(model='hammer_damped'))(touch), title='Four hammer attacks',
                bpm=68, loudness=-22.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.manifest.read_text()), args.output)), flush=True)
