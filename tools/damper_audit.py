"""Paired release diagnostics on MAPS isolated ST audio and annotated key/pedal timing.

The no-pedal and pedal files can have different MIDI velocities. Score
each strike against its own annotation. Never align a synthesized onset to
the acoustic target or extract a per-note synthesis parameter from audio.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from damper_fit import SR, TIME, anchor, band, curve, read
from notes import Note, Piano, Song, Track
from notes.ears import MertEar, check_note_onset
from notes.engine.mixer import _render_track
from notes.ir import Score
from scipy.signal import stft

MODES = ('key', 'gate', 'release', 'felt', 'register')


def control(training):
    """Fit one release time to the same early-relative, censored level curves."""
    scores = []
    for seconds in np.arange(.06, 1.21, .01):
        losses = []
        for r in training:
            old = np.clip((TIME-r['off'])/seconds, 0., 1.)
            a = (np.exp(-5.*old)-np.exp(-5.))/(1.-np.exp(-5.))
            db = 20.*np.log10(1.e-12+a)
            delta = db-np.interp(.035, TIME, db)
            floor = np.clip(r['floor']+8., -48., -15.)
            diff = np.maximum(np.array(r['free'])+delta, floor)-np.maximum(r['target'], floor)
            losses.append(np.mean(abs(diff[TIME >= .06])))
        scores.append((float(np.mean(losses)), round(float(seconds), 3)))
    return min(scores)


def synth(event, mode, seconds, boundary):
    note = event.notes[0]
    duration = note.key_offset-note.onset if mode != 'gate' else note.offset-note.onset
    instrument = Piano(model='hammer_damped', release=seconds if mode == 'release' else .18,
                       damper_model='felt' if mode in ('felt', 'register') else 'legacy',
                       undamped_from=boundary if mode == 'register' else None)
    cc = tuple((e.time, e.value/127.) for e in event.controls if e.number == 64 and e.channel == note.channel)
    part = Note(note.pitch, duration, note.velocity/127.).shift(note.onset)
    track = Track('piano', instrument, sustain_pedal=cc if mode not in ('key', 'gate') else ())
    score = Song(track(part), bpm=60, sample_rate=SR, seed=53, loudness=None).compile()
    restored = Score.from_json(score.to_json())
    if score != restored:
        raise ValueError('pedal or key timing did not round trip')
    offset, y, _ = _render_track(restored, 'piano')
    if abs(offset-round(note.onset*SR)) > 1:
        raise ValueError('unexpected render onset')
    return y.mean(0).astype(float)


def features(x, start, hz, ear):
    tone = band(x, hz)
    background = None
    if start:
        background = tone[start-round(.18*SR):start-round(.075*SR)]
    y = tone[start:]
    raw = x[start:]
    env = curve(y)-anchor(y)
    noise = None if background is None else float(10*np.log10(1.e-16+np.mean(background**2))-anchor(y))
    a = raw[:SR]
    raw_env = curve(raw)-anchor(raw)
    norm = a/np.sqrt(1.e-16+np.mean(a[round(.015*SR):round(.055*SR)]**2))
    t = np.cumsum(y[:SR]**2)
    return dict(env=env, raw_env=raw_env, noise=noise, t95=float(1000*np.searchsorted(t, .95*t[-1])/SR),
                stft=abs(stft(norm, SR, nperseg=1024, noverlap=768)[2]),
                vector=ear.embed_audio(a, SR) if ear else None)


def measure(candidate, reference, gate):
    # Score all strikes. Censor the noise-dominated tail symmetrically.
    floor = np.clip(reference['noise']+8., -48., -15.)
    delta = abs(np.maximum(reference['env'], floor)-np.maximum(candidate['env'], floor))
    broadband = abs(np.maximum(reference['raw_env'], -48.)-np.maximum(candidate['raw_env'], -48.))
    time = TIME >= .06
    released = (gate+.04 <= TIME) & (gate+.4 > TIME)
    out = dict(level_db=float(np.mean(delta[time])), released_db=float(np.mean(delta[released])),
               broadband_db=float(np.mean(broadband[time])), t95_ms=abs(candidate['t95']-reference['t95']),
               sc=float(np.linalg.norm(candidate['stft']-reference['stft'])/np.linalg.norm(reference['stft'])),
               t95=candidate['t95'], env=candidate['env'].tolist())
    if candidate['vector'] is not None:
        out['mert'] = float(candidate['vector']@reference['vector'])
    return out


def evaluate(folder, output, ear):
    calibration = json.loads((folder/'fit-results.json').read_text())
    cases = json.loads((folder/'test.json').read_text())
    prior = {c['pitch'] for c in calibration['observations']}
    seen = set(calibration['training'])
    setting = calibration['options'][0]
    if not setting['success'] or setting['boundary'] != 93:
        raise ValueError('expected the frozen staccato calibration')
    _, seconds = control(calibration['observations'])
    print('release control', seconds, flush=True)
    records = []
    for c in cases:
        digest = c['wav']['sha256']
        if c['pitch'] in prior or c['role'] != 'test' or digest in seen:
            raise ValueError('calibration pitch or duplicate reference')
        seen.add(digest)
        x, event = read(c)
        note = event.notes[0]
        hz = 440.*2**((note.pitch-69)/12.)
        ref = features(x, round(note.onset*SR), hz, ear)
        row = dict(id=c['id'], pitch=note.pitch, velocity=note.velocity, pedal=c['state'],
                   timing=asdict(check_note_onset(x, SR, hz, note.onset)),
                   key=note.key_offset-note.onset, off=note.offset-note.onset, noise=ref['noise'],
                   t95=ref['t95'], env=ref['env'].tolist())
        for mode in MODES:
            if mode == 'gate' and not c['state']:
                row[mode] = row['key']
            elif mode == 'register' and c['pitch'] < setting['boundary']:
                row[mode] = row['felt']
            else:
                y = synth(event, mode, seconds, setting['boundary'])
                row[mode] = measure(features(y, 0, hz, ear), ref, row['off'])
        records.append(row)
        output.write_text(json.dumps(dict(rows=records, seconds=seconds, boundary=setting['boundary']),
                                     indent=2, allow_nan=False)+'\n')
        print(len(records), c['id'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    ear = None
    if args.checkpoint:
        import torch
        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    evaluate(args.folder, args.output, ear)
