"""Compare unchanged diagnostic WAVs in raw and identical high-pass domains."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes.ears import load
from scipy.signal import butter, sosfiltfilt, sosfreqz, stft


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def compare(cases, audio_dir: Path, output: Path, cutoff: float = 20.):
    sr = 44100
    output.mkdir(parents=True, exist_ok=True)
    if not np.isfinite(cutoff) or cutoff <= 0 or any(cutoff >= c['f0_prior']/4 for c in cases):
        raise ValueError('cutoff must be positive and below one quarter of every known fundamental')
    sos = butter(4, cutoff, fs=sr, btype='highpass', output='sos')
    rows = []
    for i, case in enumerate(cases):
        path = Path(case['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        start = case.get('analysis_start', 0.)
        reference = load(path, sr=sr, start=start, end=start+4.).mean(0)
        labels = [*case['profiles'], *case.get('baselines', {})]
        for label in labels:
            audio_path = audio_dir/f'case-{i:02d}-{label}.wav'
            signal = load(audio_path, sr=sr).mean(0)
            row = {'id': case['id'], 'source': label,
                   'audio_sha256': hashlib.sha256(audio_path.read_bytes()).hexdigest(),
                   'fundamental_filter_gain_db': float(40*np.log10(abs(sosfreqz(
                       sos, worN=[case['f0_prior']], fs=sr)[1][0]))), 'domains': {}}
            for domain in ['raw', 'highpass']:
                ref, model = (reference, signal) if domain == 'raw' else (
                    sosfiltfilt(sos, reference), sosfiltfilt(sos, signal))
                ref = ref*.02/rms(ref[4410:13230])
                model = model*.02/rms(model[4410:13230])
                scores = {}
                for name, a, b in [('attack', 0., .14), ('early', .14, .8), ('late', 2., 3.)]:
                    sl = slice(round(a*sr), round(b*sr))
                    if min(len(ref), len(model)) < sl.stop:
                        scores[name] = None
                        continue
                    errors = []
                    for size in [512, 2048]:
                        x = abs(stft(ref[sl], sr, nperseg=size, noverlap=size//2)[2])
                        y = abs(stft(model[sl], sr, nperseg=size, noverlap=size//2)[2])
                        errors.append(float(np.linalg.norm(y-x)/max(np.linalg.norm(x), 1e-30)))
                    scores[name] = {'SC': float(np.mean(errors)),
                                    'RMS_error_db': float(20*np.log10(max(rms(model[sl])/rms(ref[sl]), 1e-30)))}
                row['domains'][domain] = scores
            rows.append(row)
            (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
            print(json.dumps(row), flush=True)


if __name__ == '__notes__':
    from notes import BassGuitar, Filter, Note, Rest, Song, Track

    source = BassGuitar.articulated()
    phrase = Note('E1', 1.4) + Note('B1', .45) + Note('A1', 1.75) + Rest(.4)
    dry = Track('direct', source)(phrase)
    high = Track('low cut', source, fx=[Filter(kind='highpass', cutoff=95.)])(phrase)
    song = Song(dry, high, title='Bass above and below the cut', bpm=82, loudness=-22.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'audio_dir', 'output']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--cutoff', type=float, default=20.)
    args = parser.parse_args()
    compare(json.loads(args.manifest.read_text()), args.audio_dir, args.output, args.cutoff)
