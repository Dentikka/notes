"""Fit three local rate/depth anchors from isolated notes and evaluate other notes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from notes import Cello, Note, Song, Track, Violin, cat
from notes.ears import MertEar, load
from notes.ears.transcribe import pitch_track
from notes.ears.vibrato import measure_vibrato
from notes.engine import RenderContext, Voice, build_instrument

SR = 44100
KITS = {'violin': Violin, 'cello': Cello}


def reference(case, shift):
    path = Path(case['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
        raise ValueError(f'wrong input hash for {case["note"]}')
    x = load(path, sr=SR).mean(0)
    size = round(.02*SR)
    frames = x[:len(x)//size*size].reshape(-1, size)
    db = 10*np.log10(1e-18+np.mean(frames**2, axis=1))
    use = np.flatnonzero(db > db.max()-18)
    start, stop = int(use[0]*size), int((use[-1]+1)*size)
    pitch = case['pitch']+shift
    hz = 440.*2**((pitch-69)/12)
    track = pitch_track(x, SR, .8*hz, 1.22*hz, hop=round(.005*SR))
    valid = abs(1200*np.log2(track.f0/hz)) < 100
    middle = (track.t >= start/SR+.15) & (track.t <= stop/SR-.15)
    row = dict(inst=case['instrument'], note=case['note'], pitch=pitch, start=start/SR, end=stop/SR)
    if stop-start < 1.4*SR or valid[middle].mean() < .8:
        row['rejected'] = 'short sustain or unsupported labelled pitch'
        return row, None
    row['coverage'] = float(valid[middle].mean())
    row['reference'] = [asdict(w) for w in measure_vibrato(x, SR, hz, start=start/SR, end=stop/SR)]
    return row, x[start:stop]


def fit(rows):
    instruments = {}
    for key, cls in KITS.items():
        group = [r['reference'] for r in rows if r['inst'] == key and 'reference' in r]
        if not group:
            continue
        knots = []
        for i in range(3):
            valid = [ws[i] for ws in group if ws[i]['rate_hz'] is not None]
            if len(valid) < 2:
                raise ValueError(f'need at least two supported observations at window {i} for {key}')
            depth = float(np.median([w['depth_cents'] for w in valid]))/100
            rate = float(np.median([w['rate_hz'] for w in valid]))
            knots.append((valid[0]['center'], depth, rate))
        _, depth, rate = knots[1]
        profile = [(t, a/depth, f/rate) for t, a, f in knots]
        profile = [(0., 0., profile[0][2]), *profile, (1., 0., profile[-1][2])]
        instruments[key] = cls(vibrato=depth, vibrato_rate=rate, vibrato_profile=profile).to_spec()
    return instruments


def compare(row, x, specs, ear):
    key, pitch = row['inst'], row['pitch']
    fitted = build_instrument(specs[key])
    v = Voice(440*2**((pitch-69)/12), pitch, len(x)/SR, .65, {})
    target = ear.embed_audio(x, SR) if ear else None
    for name, inst in [('default', KITS[key]()), ('constant', replace(fitted, vibrato_profile=())),
                       ('profile', fitted)]:
        y = inst.voice(v, RenderContext(SR, 60), np.random.default_rng(271))[:len(x)]
        windows = measure_vibrato(y, SR, v.freq, start=0., end=len(y)/SR)
        row[name] = dict(windows=[asdict(w) for w in windows],
                         mert=float(target@ear.embed_audio(y, SR)) if ear else None)


def duet(specs):
    def line(key, pitches, gain, pan):
        source = build_instrument(specs[key]) if specs else KITS[key]()
        track = Track(key, source, gain=gain, pan=pan)
        phrases = []
        for i, (a, b, vel) in enumerate(pitches):
            if b is None:
                phrase = Note(a, 3., vel)
            else:
                phrase = cat(Note(a, 2., vel), Note(b, 1., vel*.88))
                phrase = phrase.slur(str(i), transition=.018, dip_db=3.)
            phrases.append(phrase)
        return track(cat(*phrases))

    violin = [(62, 64, .54), (65, None, .62), (64, 62, .55), (60, None, .49),
              (59, 62, .58), (67, 65, .71), (64, 61, .57), (62, None, .48)]
    cello = [(38, None, .57), (41, 45, .55), (43, None, .53), (45, 43, .52),
             (40, None, .58), (46, 43, .63), (45, None, .61), (38, None, .46)]
    return Song(line('violin', violin, 0., -.17) | line('cello', cello, -1., .17),
                meter='3/4', tempo=[(0, 76), (12, 81), (18, 74), (21, 64)],
                sample_rate=SR, seed=271, title='Still water', loudness=-22)


if __name__ == '__notes__':
    path = os.environ.get('NOTES_BOW_VIBRATO')
    song = duet(json.loads(Path(path).read_text()) if path else None)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--shift', type=int, default=0, help='verified correction of note labels in semitones')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fit', type=Path)
    mode.add_argument('--evaluate', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    ear = None
    if args.checkpoint:
        import torch

        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    rows = []
    for case in json.loads(args.cases.read_text()):
        row, x = reference(case, args.shift)
        if args.evaluate and x is not None:
            compare(row, x, json.loads(args.evaluate.read_text()), ear)
        rows.append(row)
        print(case['note'], row.get('rejected', 'measured'), flush=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    if args.fit:
        args.fit.write_text(json.dumps(fit(rows), indent=2, allow_nan=False)+'\n')
