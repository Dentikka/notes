"""Lighthouse: an original piano study and an isolated-strike scale check.

Render this file with notes, setting NOTES_PIANO_SCALE to accepted, stretch,
loss, gain or treble. As a standalone program it scores numeric presets
against isolated MAPS or Iowa notes. --fit estimates an optional two-stage
treble voicing from isolated Iowa strikes. --profile tests this on other keys.
NOTES_PIANO_PROFILE selects the numeric spec for rendering, taking precedence
over NOTES_PIANO_SCALE. No reference sound enters a render.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import Note, Piano, PianoAnchor, Song, Track, VoicedPiano, place
from notes.ears import MertEar, load, string_inharmonicity
from notes.engine import Voice, build_instrument
from scipy.optimize import brentq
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


def partials(x, freq):
    """Relative strengths of the first six separately resolved spectral peaks."""
    data = x[:round(.24*SR)]
    window = np.hanning(len(data))
    spec = abs(np.fft.rfft(window*data, 32768))*2/window.sum()
    hz = np.fft.rfftfreq(32768, 1/SR)
    centers = freq*np.arange(1, 7)
    levels, contrast = [], []
    for center in centers:
        region = spec[abs(hz-center) < freq*.29]
        peak = region.max()
        levels.append(20*np.log10(peak+1e-14))
        contrast.append(20*np.log10((peak+1e-14)/(np.median(region)+1e-14)))
    return np.array(levels), np.array(contrast)


def accents(x, y):
    """Fit one bounded gain, flat to 28 ms, back to unity at 100 ms."""
    def relative(w):
        return 10*np.log10(np.mean(w[:6174]**2)/np.mean(w[4410:13230]**2))

    weight = np.interp(np.arange(6174)/SR, [.028, .1], [1., 0.])
    target = relative(x)-relative(y)

    def residual(db):
        gain = 1.+weight*(10**(db/20.)-1.)
        return 10*np.log10(np.sum((gain*y[:6174])**2)/np.sum(y[:6174]**2))-target

    if residual(0.) >= 0:
        return 0.
    return 9. if residual(9.) <= 0 else float(brentq(residual, 0., 9.))


def fit_iowa(cases, output):
    from piano_voicing import level, synth

    anchors = []
    base = instrument('stretch')
    for case in cases:
        x, background, v, _ = iowa(case)
        if not 60 <= v.pitch <= 96 or 'rejected' in dispersion(x, v):
            raise ValueError(f'unsupported treble key {v.pitch}')
        y = synth(base, v)
        a, confidence = partials(x, v.freq)
        noise, _ = partials(background, v.freq)
        b, _ = partials(y, v.freq)
        # Trust a ratio only if the mode clears both the room and local floor.
        reliability = np.clip((np.minimum(a-noise, confidence)-10.)/14., 0., 1.)
        if reliability[0] < .25:
            raise ValueError(f'unsupported fundamental {case["id"]}')
        shape = .72*reliability*np.clip((a-a[0])-(b-b[0]), -18., 10.)
        # A static modal balance and one short rise, not an envelope trace.
        settings = {'partial_gain_points': ((0., *10**(shape/20)),)}
        shaped = synth(base, replace(v, params=settings))
        prompt = accents(x, shaped)
        gain = float(np.clip(level(y)-level(shaped), -6., 6.))
        anchors.append(PianoAnchor(v.pitch, v.vel, gain, (shape+prompt, shape)))
        print(case['id'], 'prompt', round(prompt, 2), 'shape', shape.round(1), flush=True)
    piano = VoicedPiano(string_scale=base.string_scale, times=(.028, .1), anchors=tuple(anchors))
    output.write_text(json.dumps(piano.to_spec(), allow_nan=False, indent=2)+'\n')


def profile(path):
    spec = json.loads(Path(path).read_text())
    if spec.get('type') != 'voiced_piano' or not spec.get('anchors'):
        raise ValueError('expected a fitted piano profile')
    return build_instrument(spec)


def audit(cases, output, ear=None, *, piano=None):
    from piano_voicing import level, reference, synth

    modes = {k: instrument(k) for k in ('accepted', 'stretch', 'gain', 'loss', 'treble')}
    if piano is not None:
        fitted = {a.pitch for a in piano.anchors}
        if any(c['pitch'] in fitted for c in cases):
            raise ValueError('test key overlaps fitted keys')
        static = tuple(replace(a, partial_db=(a.partial_db[-1],)*2) for a in piano.anchors)
        modes = dict(accepted=BASE, stretch=modes['stretch'], static=replace(piano, anchors=static), voiced=piano)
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
        a, confidence = partials(x, v.freq)
        noise, _ = partials(background, v.freq)
        supported = np.minimum(a-noise, confidence) >= 10.
        row['partials'] = dict(count=int(sum(supported[1:])))
        for mode, source in modes.items():
            y = synth(source, v)
            b, _ = partials(y, v.freq)
            errors = abs((a-a[0])-(b-b[0]))[1:]
            row['partials'][mode] = (float(np.mean(errors[supported[1:]]))
                                     if supported[0] and any(supported[1:]) else None)
            scale = level(x)-level(y)
            if ear and mode not in ('gain', 'loss'):
                row['mert'][mode] = float(ear.embed_audio(y[:52920], SR)@reference_vector)
            for key, (sl, ref, ref_high, ref_total) in target.items():
                spectra, high, total = describe(y[sl]*10**(scale/20))
                sc = [np.linalg.norm(a-b)/max(1e-20, np.linalg.norm(b)) for a, b in zip(spectra, ref, strict=True)]
                row[key][mode] = dict(sc=float(np.mean(sc)), db=float(total-ref_total),
                                      high_db=float((high-total)-(ref_high-ref_total)))
        rows.append(row)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(row['id'], [round(row['early'][m]['high_db'], 2) for m in modes], flush=True)
    output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__notes__':
    source = os.environ.get('NOTES_PIANO_PROFILE')
    song = lighthouse(profile(source) if source else instrument(os.environ.get('NOTES_PIANO_SCALE', 'stretch')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--fit', action='store_true')
    modes.add_argument('--profile', type=Path)
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())
    if args.fit:
        fit_iowa(cases, args.output)
        raise SystemExit
    ear = None
    if args.checkpoint:
        import torch

        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    audit(cases, args.output, ear, piano=profile(args.profile) if args.profile else None)
