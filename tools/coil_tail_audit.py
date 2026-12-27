"""Dry single-coil comparison on pitch-disjoint FSBS or fret-disjoint EGFxSet notes.

Score sustained peaks independently of the full high band. Keep the original
ungated power errors for comparison. No measured tuning or pick alignment.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from coil_audit import scores
from coil_decay_fit import BANDS, STARTS
from notes import CoilResponse, SingleCoilGuitar
from notes.ears import MertEar, find_shared_lines
from notes.engine import Voice
from notes.engine.coil import OPEN
from pedal_audit import CTX, SR, audio, features
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.signal import find_peaks

WIDTH = 19200
FREQ = np.fft.rfftfreq(WIDTH, 1/SR)
WINDOW = np.hanning(WIDTH)
MODELS = ('stock', 'sustain', 'shared', 'tied', 'split')


def cut(x, t):
    start = round(t*SR)
    return x[start:start+WIDTH]


def peak_energy(x, exclude):
    """Trace peaks that stay near an earlier local maximum in each window.

    A candidate must clear both a local median by 12 dB and a fixed -70 dB
    relative to early RMS power. Mask recurring lines before linking maxima.
    Sum power near accepted bins once even where two windows overlap. A ridge
    can be a harmonic, an inharmonic resonance or a remaining interfering line.
    """
    anchor = np.mean(x[round(.14*SR):round(.8*SR)]**2)
    if not np.isfinite(anchor) or anchor < 1e-16:
        raise ValueError('invalid early level')
    prev = None
    tracks, counts = [], []
    for t in STARTS:
        frame = cut(x, t)
        if frame.shape != (WIDTH,) or not np.isfinite(frame).all():
            raise ValueError('missing or invalid decay segment')
        p = abs(np.fft.rfft(frame*WINDOW))**2*2./(WIDTH*np.sum(WINDOW**2)*anchor)
        pk = find_peaks(p)[0]
        pk = pk[(p[pk] > 16*median_filter(p, 21)[pk]) & (~exclude[pk]) & (p[pk] > 1e-7)]
        if prev is not None:
            delta = np.abs(FREQ[pk, None]-prev[None, :])
            pk = pk[np.any(delta < np.maximum(5.1, .003*prev[None, :]), axis=1)]
        prev = FREQ[pk]
        active = np.zeros(len(p), dtype=bool)
        active[pk] = True
        mask = maximum_filter1d(active, 5) & ~exclude
        tracks.append(np.add.reduceat(p*mask, np.searchsorted(FREQ, BANDS))[:-1])
        counts.append(np.histogram(prev, BANDS)[0])
    # Soft floor also penalizes a spurious candidate peak when the target is quiet.
    return 10*np.log10(1.e-7+np.array(tracks)), np.array(counts)


def validate(train, test, settings, profile):
    hashes = [c['Clean']['sha256'] for c in train+test]
    if not train or not test or len(set(hashes)) != len(hashes):
        raise ValueError('expected distinct calibration and test audio')
    if set(hashes[:len(train)]) != set(settings['calibration']):
        raise ValueError('fit and calibration files differ')
    field = 'pitch' if profile == 'fsbs' else 'fret'
    if set(c[field] for c in train) & set(c[field] for c in test):
        raise ValueError('calibration and test groups must be disjoint')
    for c in train+test:
        if c['pitch'] != OPEN[c['string']-1]+c['fret']:
            raise ValueError('bad string label')
    fitted = settings['split']['response']
    preset = CoilResponse.preset(profile)
    if not all(abs(getattr(preset, key)-value) <= 5.1e-5 for key, value in fitted.items()):
        raise ValueError('preset does not match the previously fitted settings')


def models(profile, settings, pickup):
    base = SingleCoilGuitar(pickup=pickup.lower(), amplified=False, fret_damping=1.)
    shared = CoilResponse(**settings['shared']['response'])
    split = CoilResponse.preset(profile)
    # "tied" isolates changing one secondary lifetime. "shared" was
    # independently reoptimized with equal lifetimes.
    return dict(stock=base, sustain=replace(base, sustain=settings['sustain']['response']['lifetime']),
                shared=replace(base, response=shared),
                tied=replace(base, response=replace(split, secondary=1.)), split=replace(base, response=split))


def evaluate(folder, profile, output, seed, ear):
    train_file, test_file = ('calibration', 'test') if profile == 'fsbs' else ('strat-fit', 'strat-eval')

    def load(stem):
        return json.loads((folder/(stem+'.json')).read_text())

    train, test, settings = load(train_file), load(test_file), load(train_file+'-fit')
    validate(train, test, settings, profile)
    lines = find_shared_lines([cut(audio(c['Clean']), STARTS[-1]) for c in train], SR, support=.55)
    exclude = np.zeros(len(FREQ), dtype=bool)
    exclude[list(lines.bins)] = True
    exclude = maximum_filter1d(exclude, 5)
    results = []
    for c in test:
        x = audio(c['Clean'])
        target = features(x)
        ref, count = peak_energy(x, exclude)
        ref_vec = ear.embed_audio(x[:3*SR], SR) if ear else None
        row = dict(id=c['id'], pitch=c['pitch'], string=c['string'], pickup=c['pickup'],
                   velocity=c['velocity'], seed=seed, reference=ref.tolist(), counts=count.tolist())
        hz = 440.*2**((c['pitch']-69)/12.)
        v = Voice(hz, c['pitch'], 3.2, c['velocity'], {'string': c['string']})
        for name, g in models(profile, settings, c['pickup']).items():
            signal = g.voice(v, CTX, np.random.default_rng(seed))
            y = g.inserts()[0].process(signal[None], CTX)[0]
            row[name] = scores(y, target, ref_vec, ear)
            power, peaks = peak_energy(y, exclude)
            row[name].update(track=power.tolist(), counts=peaks.tolist())
        results.append(row)
        if len(results) % 5 == 0 or len(results) == len(test):
            output.write_text(json.dumps(dict(profile=profile, excluded=lines.frequencies, rows=results),
                                         indent=2, allow_nan=False)+'\n')
            print(profile, len(results), c['id'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('profile', choices=('fsbs', 'egfx'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=271)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    ear = None
    if args.checkpoint:
        import torch
        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    evaluate(args.folder, args.profile, args.output, args.seed, ear)
