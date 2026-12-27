"""Calibrate and audit a procedural guitar using isolated fretboard notes.

Source: collegefishiesd/guitar-fretboard-notes (CC BY-SA 4.0), local Parquet
files only. Requires pyarrow for this analysis, never for playback. Fit one
player on even MIDI pitches only. Check odd pitches on the calibration session
and all positions on the other player. --equal-temperament removes measured
tuning from synthesis while retaining it for reference-band analysis.
No reference waveform, spectral phase or recorded impulse enters a score.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import warnings
from dataclasses import replace
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from notes import AcousticGuitar, SpectralBank, SpectralGuide
from notes.ears import MertEar, spectral_profile
from notes.ears.note_profile import profile_note
from notes.engine import RenderContext, Voice, build_instrument
from scipy.io import wavfile
from scipy.signal import butter, find_peaks, sosfilt, sosfiltfilt, stft

SR = 44100
FRAME = 147
CTX = RenderContext(SR, 60, seed=271)
TUNING = (64, 59, 55, 50, 45, 40)
WINDOWS = {'attack': (0., .14), 'early': (.14, .55), 'ring': (.55, .9)}


def recordings(root, source):
    import pyarrow.parquet as pq

    info = json.loads((root/'source.json').read_text())
    split = 'test' if source == 'deb' else 'train'
    name = f'{split}-00000-of-00001.parquet'
    entry = next(i for i in info['siblings'] if i['rfilename'] == 'data/'+name)
    path = root/'references'/name
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != entry['lfs']['sha256']:
            raise ValueError(f'wrong input hash for {path.name}')
    seen = set()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            if row['source'] != source:
                continue
            string, fret, pitch = row['string_number'], row['fret'], row['midi_number']
            if (not 1 <= string <= 6 or not 0 <= fret <= 12 or TUNING[string-1]+fret != pitch
                    or (string, fret) in seen or row['guitar_type'] != 'acoustic'):
                raise ValueError('inconsistent fretboard metadata')
            seen.add((string, fret))
            data = row['audio']['bytes']
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', wavfile.WavFileWarning)
                sr, x = wavfile.read(io.BytesIO(data))
            if sr != SR or x.ndim != 1 or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError('expected a finite mono float32 WAV at 44100 Hz')
            yield dict(source=source, string=string, fret=fret, pitch=pitch,
                       sha256=hashlib.sha256(data).hexdigest()), x.astype(float)
    if len(seen) != 78:
        raise ValueError('incomplete fretboard')


def attacks(x, *, threshold=17.):
    """High-band and broadband onset contrasts, grouped over 240 ms."""
    def energy(cut):
        y = sosfilt(butter(3, cut, btype='highpass', fs=SR, output='sos'), x)
        v = np.mean(y[:len(y)//FRAME*FRAME].reshape(-1, FRAME)**2, axis=1)
        return 10*np.log10(1e-14+v/max(v.max(), 1e-24))

    def change(y):
        frames = np.lib.stride_tricks.sliding_window_view(y, 25)
        diff = frames[:, 15:22].max(1)-np.median(frames[:, :12], axis=1)
        return np.pad(diff, (15, 9))

    high, wide = energy(1700), energy(65)
    score = .7*change(high)+.3*change(wide)
    peaks = find_peaks(score, height=threshold, distance=72, prominence=5.)[0]
    out = []
    for i in peaks:
        if high[i:i+15].max() < -21 or wide[i:i+20].max() < -17:
            continue
        region = high[i-4:i+10]
        start = i-4+int(np.argmax(region >= region.max()-12))-1
        out.append(int(start*FRAME))
    return out


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def highpass(x):
    return sosfiltfilt(butter(2, 65, btype='highpass', fs=SR, output='sos'), x)


def select(x, row):
    # The additional eqm session has faster repeated plucks and less silence.
    # Use it only to check the attack and initial ring, never to fit anchors.
    short = row.get('source') == 'eqm'
    size = round(.6*SR) if short else SR
    hits = attacks(x, threshold=11. if short else 17.)
    row['onsets'] = hits
    a = next((a for a, b in pairwise([*hits, len(x)]) if a >= .12*SR and b-a >= size), None)
    if a is None:
        row['rejected'] = 'insufficient time before repeat or file end'
        return None
    y = highpass(x)
    w = y[a:a+size]
    f = 440*2**((row['pitch']-69)/12)
    note = profile_note(w[:SR//2], SR, f, harmonics=4, partial_mode='tracked', analysis_window=.12)
    delta = 20*np.log10((rms(w[4410:13230])+1e-14)/(rms(y[a-4410:a-882])+1e-14))
    row.update(start=a, contrast=float(delta), hz=float(note.f0), delay=float(note.onset))
    if not note.frequency_supported or abs(1200*np.log2(note.f0/f)) > 50 or note.onset > .02 or delta < 6:
        row['rejected'] = 'unreliable pitch, onset or level'
        return None
    return w


def fit(root, output, source):
    points, rows = [], []
    for row, x in recordings(root, source):
        if row['pitch'] % 2:
            continue
        rows.append(row)
        w = select(x, row)
        if w is None:
            continue
        p = spectral_profile(w, SR, row['hz'], pitch=row['pitch'], harmonics=24,
                             demod_boundary='zero', noise_estimator='power_fit', cap_noise_energy=True)
        points.append((p, row['string']))
        print(row['string'], row['fret'], round(p.reference_hz, 2), flush=True)
    points.sort(key=lambda pair: (pair[0].pitch, pair[1]))
    profiles, strings = zip(*points, strict=True)
    bank = SpectralBank(layers=(profiles,), string_numbers=(strings,), formant_mix=.8, program=25,
                        release=.08, level=3., damp_replucks=True)
    output.write_text(json.dumps(bank.to_spec(), allow_nan=False)+'\n')
    output.with_suffix('.anchors.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


def synthesis(bank, row):
    v = Voice(row['hz'], row['pitch'], 1., .7, {'string': row['string']})
    acoustic = AcousticGuitar(fretting=True, body_sampling='fixed', damp_replucks=True)
    seed = 271+row['pitch']

    def render(inst):
        x = inst.voice(v, CTX, np.random.default_rng(seed))[None]
        for fx in inst.inserts():
            x = fx.process(x, CTX)
        return x

    carrier = render(acoustic)
    yield 'plain', highpass(carrier[0])[:SR]
    for mode, mix in [('pooled', 0.), ('conditioned', 1.)]:
        b = replace(bank, string_mix=mix)
        guide = render(b)[:, :carrier.shape[1]]
        if guide.shape[1] < carrier.shape[1]:
            guide = np.pad(guide, ((0, 0), (0, carrier.shape[1]-guide.shape[1])))
        fx = SpectralGuide(bank=b)
        result = fx.process(carrier, CTX, guide=guide)
        yield mode, highpass(result[0])[:SR]
        yield mode+'_osc', highpass(guide[0])[:SR]


def features(x, freq, ear):
    y = x*(.02/rms(x[4410:13230]))
    result = {}
    for key, (start, end) in WINDOWS.items():
        if round(end*SR) > len(y):
            continue
        w = y[round(start*SR):round(end*SR)]
        spec = [abs(stft(w, SR, nperseg=n, noverlap=n//2)[2]) for n in (512, 2048)]
        result[key] = spec, rms(w)
    # Eight harmonic-band powers relative to their sum, independent of gain.
    w = y[4410:17640]
    power = abs(np.fft.rfft(w*np.hanning(len(w)), 32768))**2
    hz = np.fft.rfftfreq(32768, 1/SR)
    h = np.array([power[abs(hz-k*freq) < freq*.24].sum() for k in range(1, 9)])
    shape = 10*np.log10(np.maximum(h/max(h.sum(), 1e-24), 1e-5))
    vec = ear.embed_audio(y[:39690], SR) if ear else None
    return result, shape, vec


def compare(x, row, bank, ear, *, equal_temperament=False):
    target, shape, vector = features(x, row['hz'], ear)
    row['reference'] = dict(shape=shape.tolist())
    freq = 440*2**((row['pitch']-69)/12) if equal_temperament else row['hz']
    row['synth_hz'] = freq
    for name, wave in synthesis(bank, dict(row, hz=freq)):
        analysis, h, v = features(wave[:len(x)], freq, ear if not name.endswith('_osc') else None)
        scores = dict(shape=h.tolist(), shape_error=float(abs(h-shape).mean()),
                      mert=float(vector@v) if v is not None else None)
        for key, (spec, level) in analysis.items():
            ref, ref_level = target[key]
            sc = [np.linalg.norm(a-b)/np.linalg.norm(b) for a, b in zip(spec, ref, strict=True)]
            scores[key] = dict(sc=float(np.mean(sc)), db=float(20*np.log10(level/ref_level)))
        row[name] = scores


def pairs(rows):
    """Compare differences for the same pitch, avoiding cross-register credit."""
    groups = {}
    for row in rows:
        if 'rejected' not in row:
            groups.setdefault(row['pitch'], []).append(row)
    for pitch, group in groups.items():
        for a, b in combinations(sorted(group, key=lambda x: x['string']), 2):
            def delta(name, left=a, right=b):
                return np.subtract(left[name]['shape'], right[name]['shape'])

            target = delta('reference')
            match = dict(pitch=pitch, strings=[a['string'], b['string']], contrast=float(abs(target).mean()))
            for name in ('plain', 'pooled', 'conditioned', 'pooled_osc', 'conditioned_osc'):
                diff = delta(name)
                match[name] = dict(mae=float(abs(diff-target).mean()), signed_match=float(diff@target))
            yield match


def evaluate(root, output, source, bank, ear, *, fitted, equal_temperament=False):
    if any(p.pitch % 2 for layer in bank.layers for p in layer):
        raise ValueError('only even calibration pitches are allowed')
    rows = []
    for row, x in recordings(root, source):
        if source == fitted and row['pitch'] % 2 == 0:
            continue
        w = select(x, row)
        if w is not None:
            compare(w, row, bank, ear, equal_temperament=equal_temperament)
        rows.append(row)
        if len(rows) % 6 == 0:
            print(len(rows), sum('rejected' in r for r in rows), 'rejected', flush=True)
    result = dict(recordings=rows, pairs=list(pairs(rows)), fitted=fitted, equal_temperament=equal_temperament)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('bank', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', choices=('eqm2', 'deb', 'eqm'))
    modes.add_argument('--fit-source', choices=('eqm2', 'deb'), default='eqm2')
    parser.add_argument('--equal-temperament', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    if args.check:
        if not args.output:
            parser.error('specify --output for evaluation')
        ear = None
        if args.checkpoint:
            import torch

            torch.set_num_threads(2)
            ear = MertEar(args.checkpoint)
        instrument = build_instrument(json.loads(args.bank.read_text()))
        anchors = json.loads(args.bank.with_suffix('.anchors.json').read_text())
        fitted, = {r['source'] for r in anchors}
        evaluate(args.folder, args.output, args.check, instrument, ear, fitted=fitted,
                 equal_temperament=args.equal_temperament)
    else:
        fit(args.folder, args.bank, args.fit_source)
