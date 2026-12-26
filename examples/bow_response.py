"""Fit static harmonic corrections on sustained notes and test different pitches."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from notes import Cello, Note, Rest, Song, Track, Violin, cat
from notes.ears import MertEar, load
from notes.engine import RenderContext, Voice, build_instrument
from scipy.signal import resample_poly, stft

SR = 22050
INSTRUMENTS = {'violin': Violin, 'cello': Cello}


def clips(cases):
    previous = None
    for row in cases:
        path = Path(row['file'])
        if path != previous:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            audio = load(path, sr=SR).mean(0)
            previous = path
        if digest != row['sha256']:
            raise ValueError(f'wrong recording hash for {path.name}')
        a, b = round(SR*row['start']), round(SR*row['end'])
        if not 0 <= a < b <= len(audio) or b-a < .5*SR:
            raise ValueError('need at least half a second within the recording')
        yield row, audio[a:b]


def spectrum(x):
    f, _, z = stft(x, SR, nperseg=4410, noverlap=3307, nfft=8192, boundary=None, padded=False)
    return f, abs(z)**2


def fundamental(x, pitch):
    """Local harmonic summation around the labelled key, retaining pitch only."""
    f, power = spectrum(x)
    grid = 440.*2**((pitch-69+np.arange(-80, 81)/100)/12)
    scores = np.zeros((len(grid), power.shape[1]))
    for h in range(1, 11):
        for i, frame in enumerate(power.T):
            scores[:, i] += np.sqrt(np.interp(grid*h, f, frame))
    cents = np.argmax(scores, axis=0)
    if np.mean((cents == 0) | (cents == len(grid)-1)) > .2:
        raise ValueError(f'unsupported pitch for key {pitch}')
    return float(np.median(grid[cents]))


def shape(x, hz):
    f, power = spectrum(x)
    h = np.rint(f/hz)
    near = abs(f-h*hz) < .30*hz
    tones = np.array([np.median(power[near & (h == i)].sum(axis=0)) for i in range(1, 21)])
    if tones.sum() < 1e-14:
        raise ValueError('insufficient harmonic energy')
    region = (f > hz*.5) & (f < 5000)
    residual = power[region & ~near].sum()/max(power[region].sum(), 1e-24)
    return 10*np.log10(tones/tones.sum()+1e-10), float(10*np.log10(residual+1e-12))


def sustain(instrument, row, hz, n, rate=SR):
    v = Voice(hz, row['pitch'], 1.1, row['velocity'], {})
    wave = instrument.voice(v, RenderContext(rate, 60), np.random.default_rng(271))
    if rate != SR:
        wave = resample_poly(wave, SR, rate)
    a = round(.18*SR)
    if a+n > round(v.dur*SR):
        raise ValueError('analysis interval would include note release')
    return wave[a:a+n]


def calibrate(cases, file):
    tables = {}
    for row, x in clips(cases):
        key = row['instrument']
        hz = fundamental(x, row['pitch'])
        y = sustain(INSTRUMENTS[key](), row, hz, len(x))
        target, _ = shape(x, hz)
        source, _ = shape(y, hz)
        gains = .75*np.clip(target-source, -18., 18.)
        tables.setdefault(key, []).append([row['pitch'], row['velocity'], *gains.tolist()])
        print(key, row['pitch'], row['dynamic'], round(hz, 2), flush=True)
    specs = {k: INSTRUMENTS[k](bow_response=table).to_spec() for k, table in tables.items()}
    file.write_text(json.dumps(specs, indent=2, allow_nan=False)+'\n')


def normalized(x):
    return x*.05/np.sqrt(np.mean(x*x))


def upper_noise(x, hz):
    """Power between nominal partials in the 5-9 kHz band, including FM and leakage."""
    f, p = spectrum(x)
    keep = (f >= 5000) & (f < 9000) & (abs(f/hz-np.rint(f/hz)) > .3)
    return float(10*np.log10(1e-14+p[keep].sum()/max(p.sum(), 1e-24)))


def evaluate(cases, specs, output, ear=None, *, controls=None, rate=SR):
    rows = []
    for row, x in clips(cases):
        key = row['instrument']
        base = build_instrument(controls[key]) if controls else INSTRUMENTS[key]()
        adjusted = build_instrument(specs[key])
        if any(p[0] == row['pitch'] for p in base.bow_response+adjusted.bow_response):
            raise ValueError('evaluation pitch was used in calibration')
        hz = fundamental(x, row['pitch'])
        target, noise = shape(x, hz)
        x = normalized(x)
        ref = abs(stft(x, SR, nperseg=2048)[2])
        embedding = ear.embed_audio(x, SR) if ear else None
        result = dict(instrument=key, pitch=row['pitch'], dynamic=row['dynamic'], hz=hz,
                      reference_interharmonic_db=noise)
        result['render_rate'] = rate
        upper = upper_noise(x, hz)
        for label, instrument in [('base', base), ('adjusted', adjusted)]:
            y = normalized(sustain(instrument, row, hz, len(x), rate))
            profile, residual = shape(y, hz)
            spec = abs(stft(y, SR, nperseg=2048)[2])
            result[label] = dict(shape_db=float(np.mean(abs(profile-target))),
                                 sc=float(np.linalg.norm(spec-ref)/np.linalg.norm(ref)),
                                 residual_error_db=residual-noise,
                                 upper_error_db=upper_noise(y, hz)-upper,
                                 mert=float(ear.embed_audio(y, SR)@embedding) if ear else None)
        rows.append(result)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(key, row['pitch'], row['dynamic'], round(hz, 2), flush=True)


def duet(specs=None, *, slurs=True):
    """Original eight-bar duet. The quarter-beat gaps separate bow strokes."""
    upper = [
        [(55, 1., .54), (57, .5, .61), (59, 1.5, .68)],
        [(60, 1.5, .69), (59, .5, .6), (57, .75, .5)],
        [(55, 1.5, .56), (59, .5, .65), (62, 1., .73)],
        [(60, 2., .7), (59, .75, .54)],
        [(57, .5, .59), (59, .5, .66), (60, 1., .77), (64, 1., .8)],
        [(62, 1.5, .79), (60, .5, .71), (59, .75, .66)],
        [(55, 1., .6), (57, .5, .57), (59, 1.5, .51)],
        [(60, 2.85, .47)],
    ]
    lower = [
        [(36, 2., .55), (40, 1., .48)], [(45, 1., .54), (43, 1., .48), (41, 1., .45)],
        [(40, 2., .55), (38, .75, .48)], [(41, 1.5, .55), (43, 1.5, .56)],
        [(45, 2., .64), (43, 1., .58)], [(41, 1., .6), (43, 1., .65), (47, .75, .6)],
        [(40, 1.5, .51), (38, 1.5, .48)], [(36, 2.85, .42)],
    ]

    def line(key, bars, gain, pan):
        source = build_instrument(specs[key]) if specs else INSTRUMENTS[key]()
        track = Track(key, source, gain=gain, pan=pan)
        phrases = []
        for i, notes in enumerate(bars):
            part = cat(*(Note(p, length, velocity) for p, length, velocity in notes))
            if slurs:
                part = part.slur(f'stroke-{i}', transition=.047 if key == 'violin' else .063)
            phrases.append(part)
            if part.dur < 3:
                phrases.append(Rest(3-part.dur))
        return track(cat(*phrases))

    return Song(line('violin', upper, 0., -.19) | line('cello', lower, -2., .19),
                bpm=78, meter='3/4', tempo=[(0, 78), (6, 82), (12, 86), (18, 75), (21, 64)],
                sample_rate=44100, seed=271, title='Willow crossing', loudness=-22)


if __name__ == '__notes__':
    path = os.environ.get('NOTES_BOW_RESPONSE')
    song = duet(json.loads(Path(path).read_text()) if path else None, slurs=os.environ.get('NOTES_SLURS') != '0')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('table', type=Path)
    parser.add_argument('--evaluate', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--controls', type=Path, help='optional baseline instrument specs')
    parser.add_argument('--rate', type=int, choices=[22050, 44100], default=SR, help='evaluation render rate')
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())
    if args.evaluate:
        ear = None
        if args.checkpoint:
            import torch

            torch.set_num_threads(2)
            ear = MertEar(args.checkpoint)
        controls = json.loads(args.controls.read_text()) if args.controls else None
        evaluate(cases, json.loads(args.table.read_text()), args.evaluate, ear, controls=controls, rate=args.rate)
    else:
        if args.controls or args.rate != SR:
            parser.error('--controls and alternate render rates require --evaluate')
        calibrate(cases, args.table)
