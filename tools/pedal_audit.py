"""Calibrate analytic drive stages on isolated, paired EGFxSet notes.

Dry files are analysis inputs only. No audio or complex spectral information
is exported. EGFxSet normalizes each file, so absolute voltage gain is unknown.
Usage: python tools/pedal_audit.py fit.json TubeScreamer warm.json
Then pass an independent manifest and --evaluate results.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import GuitarAmp, PedalDrive
from notes.ears import MertEar
from notes.engine import RenderContext, build_effect, read_wav
from scipy.optimize import least_squares
from scipy.signal import stft, welch

SR = 48000
CTX = RenderContext(SR, 60)
PRE = 1024
FRAME = 2048
FIT_AT = (0., .35, 1.15, 2.65)
STAGES = ('TubeScreamer', 'BluesDriver', 'RAT')
WINDOWS = dict(attack=(0., .14), early=(.14, .8), late=(2., 3.))
# Pre-emphasis, nonlinear transfer and post-filter bounds in effect units.
LOW = (0., 40., -36., 500., 0., -.65, 0., 100., -24., 500.)
HIGH = (80., 3000., 3., 21000., 1., .65, 10., 12000., 10., 22000.)
START = {
    'TubeScreamer': (42., 720., -21., 6000., .65, .04, 1., 1300., -9., 5400.),
    'BluesDriver': (60., 250., -12., 10000., .99, .15, .12, 3400., -2., 16000.),
    'RAT': (66., 550., -12., 6000., .98, .04, .08, 2000., -1., 3800.),
}


def audio(entry):
    path = Path(entry['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError(f'wrong input hash for {path.name}')
    x, sr = read_wav(path)
    # Native dry files differ slightly at the trailing boundary. All windows
    # end by 3 seconds. Keep filter context beyond that, without resampling
    # or shifting any strike.
    if sr != SR or x.shape[0] != 1 or x.shape[1] < 3.1*SR or not np.isfinite(x).all() or abs(x).max() < 1e-6:
        raise ValueError(f'expected at least 3.1 s of non-silent mono at 48 kHz: {path.name}')
    return x[0]


def segments(x):
    """Fixed time windows with one-sided filter warm-up, no alignment to peaks."""
    padded = np.pad(x, (PRE, 0))
    return np.stack([padded[round(t*SR):round(t*SR)+PRE+FRAME] for t in FIT_AT])


def power_db(p):
    return 10*np.log10(np.maximum(1e-18, p))


def bands(frequencies):
    return np.searchsorted(frequencies, np.r_[0., np.geomspace(140., 16000., 20)])


def descriptor(batch):
    """Shape and level changes in time. Keep one normalization per note."""
    x = batch[..., PRE:PRE+FRAME]
    power = abs(np.fft.rfft(x*np.hanning(FRAME), axis=-1))**2
    b = np.add.reduceat(power, bands(np.fft.rfftfreq(FRAME, 1/SR)), axis=-1)[..., :-1]
    total = b.sum(-1, keepdims=True)
    shape = np.maximum(-50., power_db(b)-power_db(total))
    level = power_db(total)
    return np.concatenate([shape, 3.*(level-level.mean(axis=1, keepdims=True))], axis=-1)


def model(p):
    gain, tight, bass, bandwidth, compression, bias, direct, presence, tilt, cutoff = p
    return PedalDrive(gain_db=gain, tight_hz=tight, bass_db=bass, bandwidth_hz=bandwidth,
                      compression=compression, bias=bias, direct=direct, presence_hz=presence,
                      presence_db=tilt, cutoff_hz=cutoff, trim_db=0.)


def reference_amp(p):
    return GuitarAmp(drive=p[0], tone=p[1]), float(p[2])


def fit(cases, effect):
    if not cases or any(case['role'] != 'fit' for case in cases):
        raise ValueError('fit split required')
    source = np.stack([segments(audio(c['Clean'])) for c in cases])
    target = descriptor(np.stack([segments(audio(c[effect])) for c in cases]))
    dry = source.reshape(-1, PRE+FRAME)

    def cost(p):
        if len(p) == 3:
            amp, db = reference_amp(p)
        else:
            amp, db = model(p), 0.
        y = amp.process(dry*10**(db/20.), CTX)
        return (descriptor(y.reshape(source.shape))-target).ravel()

    def solve(x0, bounds):
        result = least_squares(cost, x0, bounds=bounds, x_scale='jac', loss='soft_l1', f_scale=3.,
                               max_nfev=38, ftol=2e-5, xtol=2e-5, diff_step=.001)
        print(effect, result.nfev, result.message, 'MAE', round(float(abs(result.fun).mean()), 3),
              np.round(result.x, 3), flush=True)
        return result

    stock = solve([.7, .45, 10.], ([.05, 0., -24.], [1., 1., 48.]))
    tuned, boost = reference_amp(stock.x)
    optimized = solve(START[effect], (LOW, HIGH))
    pedal = model(optimized.x)
    # Set a practical mix level independent of the normalized hardware files.
    x = dry[:, :PRE+FRAME]
    control = GuitarAmp(drive=.65).process(x, CTX)
    y = pedal.process(x, CTX)
    trim = float(20*np.log10(np.linalg.norm(control[:, PRE:])/np.linalg.norm(y[:, PRE:])))
    pedal = replace(pedal, trim_db=trim)
    return dict(effect=effect, dry_hashes=[c['Clean']['sha256'] for c in cases],
                wet_hashes=[c[effect]['sha256'] for c in cases], stock=GuitarAmp(drive=.65).to_spec(),
                tuned=tuned.to_spec(), boost_db=boost, pedal=pedal.to_spec(),
                training_mae=[float(abs(r.fun).mean()) for r in (stock, optimized)],
                iterations=[int(r.nfev) for r in (stock, optimized)],
                status=[int(r.status) for r in (stock, optimized)])


def features(x):
    anchor = np.sqrt(np.mean(x[round(.14*SR):round(.8*SR)]**2))
    if not np.isfinite(anchor) or anchor < 1e-10:
        raise ValueError('silent or invalid normalization interval')
    norm = x/anchor
    out = {}
    for key, (a, b) in WINDOWS.items():
        w = norm[round(a*SR):round(b*SR)]
        f, p = welch(w, SR, nperseg=2048, noverlap=1536)
        profile = np.maximum(-50., power_db(np.add.reduceat(p, bands(f))[:-1]/p.sum()))
        edge = float(power_db(p[(f >= 2500.) & (f < 6000.)].sum()/p.sum()))
        spectrum = [abs(stft(w, SR, nperseg=size)[2]) for size in (512, 2048)]
        out[key] = (profile, edge, spectrum, float(power_db(np.mean(w*w))))
    return out


def compare(x, label, setup, target, embedding, ear):
    gain = setup['boost_db'] if label == 'tuned' else 0.
    stage = build_effect(setup[label])
    y = stage.process(x[None]*10**(gain/20.), CTX)[0]
    scores = {}
    for key, (profile, edge, spectrum, level) in features(y).items():
        ref, share, specs, rms = target[key]
        sc = [np.linalg.norm(a-b)/max(1e-15, np.linalg.norm(b)) for a, b in zip(spectrum, specs, strict=True)]
        scores[key] = dict(sc=float(np.mean(sc)), shape_db=float(abs(profile-ref).mean()),
                           level_db=level-rms, edge_db=edge-share)
    if ear and label != 'stock':
        scores['mert'] = float(ear.embed_audio(y[:3*SR], SR)@embedding)
    return scores


def evaluate(cases, setup, output, ear=None):
    rows = []
    effect = setup['effect']
    used = set(setup['dry_hashes']+setup['wet_hashes'])
    for c in cases:
        for key in ('Clean', effect):
            digest = c[key]['sha256']
            if digest in used:
                raise ValueError('repeated or training audio in test')
            used.add(digest)
        x, y = audio(c['Clean']), audio(c[effect])
        target = features(y)
        embedding = ear.embed_audio(y[:3*SR], SR) if ear else None
        row = dict(id=c['id'], pickup=c['pickup'], role=c['role'], pitch=c['pitch'])
        for name in ('stock', 'tuned', 'pedal'):
            row[name] = compare(x, name, setup, target, embedding, ear)
        rows.append(row)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(effect, c['id'], round(row['pedal']['early']['shape_db'], 3), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('effect', choices=STAGES)
    parser.add_argument('settings', type=Path)
    parser.add_argument('--evaluate', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())
    if not args.evaluate:
        setup = fit(cases, args.effect)
        args.settings.write_text(json.dumps(setup, indent=2, allow_nan=False)+'\n')
    else:
        params = json.loads(args.settings.read_text())
        if params['effect'] != args.effect:
            parser.error('settings do not match test effect')
        ear = None
        if args.checkpoint:
            import torch

            torch.set_num_threads(2)
            ear = MertEar(args.checkpoint)
        evaluate(cases, params, args.evaluate, ear)
