"""Lighthouse: an original piano study and an isolated-strike scale check.

Render this file with notes, setting NOTES_PIANO_SCALE to accepted, stretch,
loss, gain or treble. As a standalone program it scores numeric presets
against isolated MAPS or Iowa notes. No reference sound enters a render.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import Note, Piano, Song, Track, place
from notes.ears import MertEar, load, string_inharmonicity
from notes.engine import Voice
from scipy.signal import butter, sosfilt, stft, welch

SR = 44100
BASE = Piano(model='hammer_damped')
# Log-linear B trend from resolved MAPS partials, limited to MIDI 60..93.
# Fade in from the unchanged lower hand. The two upper controls are
# conservative starting values from the supported MAPS high-band deficits.
SCALE = ((55, .00012, 0., 1.), (60, .000237, 0., 1.), (67, .000462, 0., 1.),
         (72, .000744, 6., .68), (93, .005519, 6., .68))
WINDOWS = {'attack': (0., .14), 'early': (.14, .6), 'ring': (.6, 1.2)}


def instrument(mode):
    if mode == 'accepted':
        return BASE
    if mode not in ('stretch', 'gain', 'loss', 'treble'):
        raise ValueError(f'unknown piano scale {mode}')
    grid = tuple((key, b, db if mode in ('gain', 'treble') else 0., loss if mode in ('loss', 'treble') else 1.)
                 for key, b, db, loss in SCALE)
    return replace(BASE, string_scale=grid)


def lighthouse(piano):
    # A quiet answer between two statements of the opening motif in 6/8.
    bars = [
        ((45, 52, 60), [(76, .75), (81, .25), (83, .5), (84, 1.), (83, .5)], .53),
        ((41, 48, 57), [(81, 1.5), (79, .5), (76, 1.)], .46),
        ((48, 55, 64), [(74, .5), (76, .5), (79, .5), (86, 1.), (84, .5)], .59),
        ((43, 50, 59), [(83, 1.5), (79, 1.), (74, .5)], .47),
        ((38, 45, 53), [(77, 1.), (76, .5), (74, 1.25)], .34),
        ((40, 47, 56), [(71, .5), (74, .5), (76, .5), (80, 1.), (83, .5)], .44),
        ((45, 52, 60), [(84, .75), (88, .25), (89, .5), (88, 1.), (84, .5)], .67),
        ((41, 48, 57), [(81, .75), (84, .25), (86, .5), (88, 1.5)], .58),
        ((40, 47, 56), [(86, 1.), (83, .5), (80, .5), (76, 1.)], .46),
        ((45, 52, 60), [(72, .5), (76, .5), (81, 1.95)], .37),
    ]
    events = []
    for i, (bass, line, strength) in enumerate(bars):
        start = i*3
        for j, key in enumerate(bass):
            at = (.0, .5, 1.5)[j]
            n = Note(key, 2.92-at, strength*(.80, .64, .70)[j]).param(source_gain_db=-14.)
            events.append((start+at, n))
        cursor = 0.
        for key, length in line:
            v = strength*(1.04 if cursor in (0., 1.5) else .79 if length < .5 else .91)
            events.append((start+cursor+.012, Note(key, length*.97, v)))
            cursor += length
    return Song(Track('piano', piano)(place(events, length=30)), bpm=92, meter='6/8',
                tempo=[(0, 92), (6, 98), (9, 91), (12, 82), (15, 91), (18, 102), (24, 89), (27, 73)],
                seed=271, sample_rate=SR, title='Lighthouse', loudness=-24.)


def onset_sample(x, freq):
    """Find an isolated treble key attack without triggering on bass rumble."""
    filtered = sosfilt(butter(2, [.86*freq, 1.14*freq], fs=SR, btype='bandpass', output='sos'), x)
    frames = filtered[:len(x)//98*98].reshape(-1, 98)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    start = (int(np.argmax(rms >= .1*rms.max()))-1)*98
    if start < round(.08*SR) or len(x) < start+round(1.5*SR):
        raise ValueError('need a clean onset and full ring')
    background = filtered[max(0, start-round(.22*SR)):start-round(.02*SR)]
    if rms.max() < max(1e-8, 10*np.sqrt(np.mean(background**2))):
        raise ValueError('insufficient onset contrast')
    return start


def iowa(case):
    path = Path(case['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
        raise ValueError(f'wrong input hash for {case["id"]}')
    x = load(path, sr=SR, end=4.).mean(0)
    pitch = case['pitch']
    velocity = {'pp': .27, 'mf': .65, 'ff': .9}[case['dynamic']]
    voice = Voice(440*2**((pitch-69)/12), pitch, 1.5, velocity, {})
    start = onset_sample(x, voice.freq)
    background = x[max(0, start-round(.22*SR)):start-round(.02*SR)]
    return x[start:start+round(1.5*SR)], background, voice, start/SR


def describe(frame):
    spec = [abs(stft(frame, SR, nperseg=n)[2]) for n in (512, 2048)]
    hz, power = welch(frame, SR, nperseg=2048)
    return spec, 10*np.log10(1e-20+power[hz > 4000].sum()), 10*np.log10(1e-20+power.sum())


def dispersion(x, voice):
    measurement = string_inharmonicity(x, SR, voice.freq, start=.10, end=.32)
    result = dict(hz=measurement.f0, b=measurement.stiffness, reliable=measurement.reliable,
                  reason=measurement.reason, shape_rms=measurement.shape_rms_cents)
    if measurement.f0 is None or abs(1200*np.log2(measurement.f0/voice.freq)) > 45:
        result['rejected'] = 'unsupported pitch'
        return result
    for mode in ('accepted', 'stretch'):
        b = instrument(mode).string_response(voice.pitch)[0]
        errors = [1200*np.log2(p.ratio/np.sqrt((1+b*p.number**2)/(1+b)))
                  for p in measurement.partials if p.accepted and p.ratio is not None and p.ratio > 0]
        result[mode] = float(np.mean(np.abs(errors))) if measurement.reliable else None
    return result


def audit(cases, output, ear=None):
    from piano_voicing import level, reference, synth

    rows = []
    for case in cases:
        x, background, v, onset = reference(case) if 'midi' in case else iowa(case)
        row = dict(id=case['id'], pitch=v.pitch, velocity=v.vel, onset=onset, dispersion=dispersion(x, v))
        if 'rejected' in row['dispersion']:
            rows.append(row)
            print(row['id'], row['dispersion']['rejected'], flush=True)
            continue
        _, noise_high, noise_all = describe(background)
        target = {}
        for key, (a, b) in WINDOWS.items():
            sl = slice(round(a*SR), round(b*SR))
            spec, high, total = describe(x[sl])
            target[key] = sl, spec, high, total
            row[key] = dict(high_snr=float(high-noise_high), snr=float(total-noise_all))
        reference_vector = ear.embed_audio(x[:52920], SR) if ear else None
        row['mert'] = {}
        for mode in ('accepted', 'stretch', 'gain', 'loss', 'treble'):
            y = synth(instrument(mode), v)
            scale = level(x)-level(y)
            if ear and mode in ('accepted', 'stretch', 'treble'):
                row['mert'][mode] = float(ear.embed_audio(y[:52920], SR)@reference_vector)
            for key, (sl, ref, ref_high, ref_total) in target.items():
                spectra, high, total = describe(y[sl]*10**(scale/20))
                sc = [np.linalg.norm(a-b)/max(1e-20, np.linalg.norm(b)) for a, b in zip(spectra, ref, strict=True)]
                row[key][mode] = dict(sc=float(np.mean(sc)), db=float(total-ref_total),
                                      high_db=float((high-total)-(ref_high-ref_total)))
        rows.append(row)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(row['id'], [round(row['early'][m]['high_db'], 2) for m in ('accepted', 'treble')], flush=True)
    output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__notes__':
    song = lighthouse(instrument(os.environ.get('NOTES_PIANO_SCALE', 'treble')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    ear = None
    if args.checkpoint:
        import torch

        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    audit(json.loads(args.manifest.read_text()), args.output, ear)
