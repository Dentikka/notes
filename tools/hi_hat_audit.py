"""Measure isolated synthetic hats against a hash-checked hit manifest.

Rows require path, sha256, kit, art, role, n, velocity. Real recordings are
only measurement targets. Each synthetic voice is triggered on a RockKit
track. For an open/close reference, provide the same acoustic closure cue
to all kits. It is not a measurement of the actual pedal position.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes import Note, RockKit, Song, Track, place
from notes.ears import MertEar, load
from notes.engine import RenderContext
from notes.engine.mixer import _render_voices
from scipy.signal import welch

SR = 44100
WINDOW = {'closed': .38, 'half': .65, 'open': 1., 'long': 1.8, 'foot': .38}
MODES = ('legacy', 'timed', 'neutral', 'plates')
SEEDS = (17, 271, 478)


def align(x):
    if not len(x) or not np.isfinite(x).all() or abs(x).max() < 1e-8:
        raise ValueError('silent or invalid audio')
    start = int(np.flatnonzero(abs(x) > .05*abs(x).max())[0])
    return x[start:], start


def closure(x):
    """Last substantial energy crest before the final 10 dB fall, at 10 ms resolution."""
    frames = x[:len(x)//441*441].reshape(-1, 441)
    energy = np.mean(frames**2, axis=1)
    if len(energy) < 28:
        raise ValueError('too little audio for a closure cue')
    last = 13+int(np.flatnonzero(energy[13:] >= .1*energy[13:].max())[-1])
    first = max(13, last-8)
    peak = first+int(np.argmax(energy[first:last+1]))
    return .01*peak+.005


def synth(art, velocity, kit, mode, seed, cue, *, opening=None, full_tail=False):
    plates = mode in ('neutral', 'plates', 'long_ring', 'diffuse')
    color = .5 if mode == 'neutral' else float(kit == 'colomboADK')
    model = 'long_ring' if mode in ('long_ring', 'diffuse') else 'plates'
    source = RockKit(hat_model=model, hat_color=color, hat_diffusion=float(mode == 'diffuse')) if plates else RockKit()
    gap = {'closed': 0., 'foot': 0., 'half': .5}.get(art, 1.) if opening is None else opening
    # Use the old open voice with a shorter ring for half-open, and also
    # compare an old-voice control with approximate matched durations.
    if art == 'foot':
        hit = Note(44, .05, velocity)
    else:
        if mode == 'timed':
            decay = {'closed': 1.2, 'half': .30, 'open': .69, 'long': 1.8, 'close': .69}[art]
        else:
            decay = {'half': 1. if plates else .28, 'long': 2.2 if plates else 1.8}.get(art, 1.)
        if art == 'half' and not plates and opening is not None:
            # A continuous legacy control interpolates the amplitude time
            # constants between closed and open on a log scale.
            low, high = (.035*1.2, .45*.69) if mode == 'timed' else (.035, .45)
            decay = low*(high/low)**gap/.45
        hit = Note(42 if art == 'closed' else 46, .05, velocity).param(decay=decay)
        if plates:
            hit = hit.param(hat_openness=gap)
    events = [(0., hit)]
    if cue is not None:
        events.append((cue, Note(44, .05, velocity)))
    score = Song(Track('hat', source)(place(events)), seed=seed, sample_rate=SR, bpm=60).compile()
    ctx = RenderContext(SR, 60, seed=seed)
    duration = cue+.3 if cue is not None else WINDOW[art]+.1
    if full_tail:
        duration = max(duration, *(float(e.time)+source.release_time_for(dict(e.params)) for e in score.events))
    return _render_voices(source, score.events, score.tempo_map(), ctx, round(duration*SR), 'hat')


def features(x, ear):
    y = x/np.sqrt(np.mean(x[:round(.025*SR)]**2))
    t = np.cumsum(y*y)
    q95 = np.searchsorted(t, .95*t[-1])*1000./SR
    frames = y[:len(y)//441*441].reshape(-1, 441)
    levels = 10*np.log10(1e-14+np.mean(frames**2, axis=1))
    f, p = welch(y[:round(.18*SR)], SR, nperseg=1024, noverlap=768)
    centroid = f@p/p.sum()
    edges = np.geomspace(150., 18000., 25)
    bands = np.array([p[(f >= a) & (f < b)].sum() for a, b in zip(edges[:-1], edges[1:], strict=True)])
    db = 10*np.log10(np.maximum(1e-6, bands/p.sum()))
    vector = ear.embed_audio(y, SR) if ear else None
    return db, levels, float(centroid), float(q95), vector


def tail_times(x):
    energy = np.cumsum(x*x)
    return np.searchsorted(energy, np.array([.50, .95, .99])*energy[-1])*1000./SR


def texture(x):
    """Fraction of power in the 18 largest bins and power centroid at 10.77 Hz/bin."""
    f, p = welch(x, SR, nperseg=4096, noverlap=3072)
    if p.sum() < 1e-20:
        raise ValueError('silent texture interval')
    return np.array([np.partition(p, -18)[-18:].sum()/p.sum(), f@p/p.sum()])


def measure(case, raw, ear=None, *, full_tail=False, compare_texture=False):
    ref, start = align(raw)
    art = case['art']
    cue = closure(ref) if art == 'close' else None
    span = cue+.14 if cue is not None else WINDOW[art]
    n = min(len(ref), round(SR*span))
    if n < .25*SR or (cue is not None and n/SR < cue+.06):
        raise ValueError(f'insufficient reference duration for {case["path"]}')
    spectrum, levels, centroid, q95, target = features(ref[:n], ear)
    row = {k: case[k] for k in ('kit', 'art', 'n', 'velocity', 'role')}
    row.update(offset=start, seconds=n/SR, cue=cue, centroid=centroid, q95_ms=q95)
    transfer = case['kit'] == 'salamander'
    gap = case['opening'] if transfer else None
    row.update(opening=case.get('opening'), file=Path(case.get('path', '')).name)
    if full_tail:
        row['full_ms'] = tail_times(ref).tolist()
    modes = (*MODES, 'long_ring') if full_tail else MODES
    windows = {'middle': slice(24255, SR), 'late': slice(SR, 77175)}
    if compare_texture:
        if not full_tail or not transfer or len(ref) < 77175:
            raise ValueError('texture needs a full 1.75 s Salamander tail')
        modes = ('long_ring', 'diffuse')
        for key, sl in windows.items():
            row[key] = texture(ref[sl]).tolist()
    for mode in modes:
        if transfer and mode == 'plates':
            continue  # The independent kit has no fitted color.
        row[mode] = []
        for seed in SEEDS:
            y, _ = align(synth(art, row['velocity'], row['kit'], mode, seed, cue, opening=gap, full_tail=full_tail))
            if len(y) < n:
                raise ValueError('short render buffer')
            db, env, center, duration, vector = features(y[:n], ear if seed == SEEDS[0] else None)
            errors = abs(np.maximum(env, -60.)-np.maximum(levels, -60.))
            supported = np.maximum(env, levels) > -45.
            score = dict(seed=seed, spectrum_db=float(abs(db-spectrum).mean()),
                         envelope_db=float(errors[supported].mean()), centroid_hz=abs(center-centroid),
                         q95_ms=abs(duration-q95), mert=float(vector@target) if vector is not None else None)
            if full_tail:
                times = tail_times(y)
                score['full_ms'] = times.tolist()
                for percent, error in zip((50, 95, 99), abs(times-row['full_ms']), strict=True):
                    score[f'full{percent}_ms'] = float(error)
            if compare_texture:
                for key, sl in windows.items():
                    shape = texture(y[sl])
                    score[key] = shape.tolist()
                    score[key+'_mae'] = abs(shape-row[key]).tolist()
            if cue is not None:
                # The 10 ms frame containing the cue and twelve subsequent frames.
                i = int(cue*100)
                score['closure_db'] = float(errors[i:i+13].mean())
            row[mode].append(score)
    return row


def audit(cases, output, ear=None, *, full_tail=False, compare_texture=False):
    seen = set()
    rows = []
    for case in cases:
        path = Path(case['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
            raise ValueError(f'wrong input hash for {path.name}')
        raw = load(path, sr=SR).mean(0)
        aligned, _ = align(raw)
        digest = hashlib.sha256((aligned/abs(aligned).max()).tobytes()).hexdigest()
        if digest in seen:
            raise ValueError(f'duplicate decoded hit {path.name}')
        seen.add(digest)
        row = measure(case, raw, ear if case['role'] == 'check' else None,
                      full_tail=full_tail, compare_texture=compare_texture)
        rows.append(row)
        print(path.name, row['cue'], round(row['seconds'], 3), flush=True)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--full-tail', action='store_true', help='measure full energy times and long-ring hats')
    parser.add_argument('--texture', action='store_true', help='compare late texture of freely ringing Salamander hits')
    args = parser.parse_args()
    ear = None
    if args.checkpoint:
        import torch

        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    cases = json.loads(args.manifest.read_text())
    if args.texture:
        cases = [case for case in cases if case['art'] in ('open', 'half') and case['opening'] >= .75]
    audit(cases, args.output, ear, full_tail=args.full_tail or args.texture, compare_texture=args.texture)
