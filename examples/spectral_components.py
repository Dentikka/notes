"""Frozen-profile tone/noise ablation with one common reference/model gain."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import SpectralProfile, SpectralTone
from notes.ears import load
from notes.engine import RenderContext, Voice
from scipy.signal import stft


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def probe(cases, profiles: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    sr = 44100
    rows = []
    for i, case in enumerate(cases):
        path = Path(case['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        reference = load(path, sr=sr, end=4.).mean(0)
        profile_path = profiles/f'case-{i:02d}.profile.json'
        profile = SpectralProfile.from_dict(json.loads(profile_path.read_text()))
        zero_tones = tuple((0.,)*len(profile.times) for _ in profile.amplitudes)
        zero_noise = tuple((0.,)*len(profile.times) for _ in profile.noise_rms)
        sources = {'all': profile, 'tones': replace(profile, noise_rms=zero_noise),
                   'noise': replace(profile, amplitudes=zero_tones)}
        audio = {name: SpectralTone(profile=p).voice(
            Voice(profile.reference_hz, case['pitch'], len(reference)/sr, .7, {}),
            RenderContext(sr, 60), np.random.default_rng(271)) for name, p in sources.items()}
        difference = float(np.max(abs(audio['all']-audio['tones']-audio['noise'])))
        assert difference < 1e-12
        anchor = slice(round(.1*sr), round(.3*sr))
        target = reference*.02/rms(reference[anchor])
        gain = .02/rms(audio['all'][anchor])
        row = {'id': case['id'], 'profile_sha256': hashlib.sha256(profile_path.read_bytes()).hexdigest(),
               'decomposition_max_error': difference, 'windows': {}}
        for label, a, b in [('attack', 0., .14), ('early', .14, .8), ('middle', .8, 1.6), ('late', 2., 3.)]:
            if len(reference) < round(b*sr):
                continue
            sl = slice(round(a*sr), round(b*sr))
            window = {}
            for name, x in audio.items():
                block = x[sl]*gain
                errors = []
                for size in [512, 2048]:
                    r = abs(stft(target[sl], sr, nperseg=size, noverlap=size//2)[2])
                    y = abs(stft(block, sr, nperseg=size, noverlap=size//2)[2])
                    errors.append(float(np.linalg.norm(y-r)/max(np.linalg.norm(r), 1e-30)))
                window[name] = {'SC': float(np.mean(errors)),
                                'RMS_relative_reference_db': float(20*np.log10(max(rms(block)/rms(target[sl]), 1e-30)))}
            row['windows'][label] = window
        rows.append(row)
        (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(json.dumps(row), flush=True)
    return rows


if __name__ == '__notes__':
    from notes import Note, Rest, Song, Track, cat

    base = SpectralProfile(ratios=(1., 2.003, 3.01), times=(0., .008, .22, 1.4),
                           amplitudes=((0., .21, .14, .04), (0., .14, .06, .01), (0., .08, .02, 0.)),
                           noise_bands=((1200., 7000.),), noise_rms=((0., .045, .008, 0.),))
    tones = replace(base, noise_bands=(), noise_rms=())
    noise = replace(base, amplitudes=((0.,)*4,)*3)
    phrase = Note('A4', 1.4) + Rest(.4)
    song = Song(cat(*(Track(name, SpectralTone(profile=p))(phrase)
                      for name, p in [('tones', tones), ('noise', noise), ('together', base)])),
                title='Tones, residual and sum', bpm=60, loudness=-22.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('profiles', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    probe(json.loads(args.manifest.read_text()), args.profiles, args.output)
