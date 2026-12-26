"""Fit hammer readout controls on isolated piano strikes and check held keys.

The JSON manifest has path, midi, sha256, midi_sha256, pitch and id per row.
Each file pair must contain one sustained, pedal-off strike. Rendering a new
score only needs the fitted numeric spec.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from notes import Note, Piano, PianoAnchor, Song, Track, VoicedPiano, place
from notes.ears import MertEar
from notes.engine import RenderContext, Voice, build_instrument, read_wav
from notes.performance import read_midi_performance
from scipy.signal import stft, welch

SR = 44100
TIMES = (.025, .14, .35, .65, .95, 1.35)
WINDOWS = {'attack': (0., .14), 'early': (.14, .6), 'ring': (.8, 1.35)}
ACCEPTED = Piano(model='hammer_damped')


def db(x):
    return float(10*np.log10(1e-20+np.mean(x*x)))


def level(x):
    return db(x[4410:13230])


def reference(case):
    for field, checksum in [('path', 'sha256'), ('midi', 'midi_sha256')]:
        if hashlib.sha256(Path(case[field]).read_bytes()).hexdigest() != case[checksum]:
            raise ValueError(f'wrong input hash for {case["id"]}')
    performance = read_midi_performance(case['midi'])
    if len(performance.notes) != 1:
        raise ValueError('expected one isolated piano note')
    n = performance.notes[0]
    if n.pitch != case['pitch'] or n.key_offset-n.onset < 1.6 or n.offset != n.key_offset:
        raise ValueError('expected matching sustained pedal-off note')
    x, sr = read_wav(case['path'])
    if sr != SR:
        raise ValueError('expected 44100 Hz')
    x = x.mean(axis=0)
    onset = round(n.onset*sr)
    if onset < sr//4 or len(x) < onset+round(1.6*sr):
        raise ValueError('insufficient background or sustain')
    background = x[onset-sr//4:onset-sr//20]
    # 2.22 ms frames, one frame of lead, no search beyond the initial strike.
    frames = x[onset:onset+8820].reshape(-1, 98)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    if rms.max() < 1e-8 or 20*np.log10(rms.max()) < db(background)+15:
        raise ValueError('unsupported strike')
    lag = max(0, int(np.argmax(rms >= .1*rms.max()))-1)*98
    if lag > .08*sr:
        raise ValueError('strike too far from MIDI onset')
    audio = x[onset+lag:onset+lag+round(1.5*sr)]
    voice = Voice(440*2**((n.pitch-69)/12), n.pitch, 1.5, n.velocity/127, {})
    return audio, background, voice, lag/sr


def synth(instrument, voice):
    return instrument.voice(voice, RenderContext(SR, 60), np.random.default_rng(271))[:round(1.5*SR)]


def peaks(x, hz, time):
    """Local peak amplitudes, retaining no complex spectral information."""
    center = round(SR*time)
    radius = min(center, round(.045*SR))
    frame = x[center-radius:center+radius]
    window = np.hanning(len(frame))
    spectrum = 2*abs(np.fft.rfft(frame*window, 8192))/window.sum()
    f = np.fft.rfftfreq(8192, 1/SR)
    return np.array([20*np.log10(1e-12+np.max(spectrum[abs(f-k*hz) < hz*.29], initial=0.))
                     for k in range(1, 9)])


def fit(cases, output, *, attack_only=False):
    rows = []
    for case in cases:
        x, background, voice, lag = reference(case)
        y = synth(ACCEPTED, voice)
        delta = level(x)-level(y)
        noise = peaks(background, voice.freq, .1)
        corrections = []
        for t in TIMES:
            a, b = peaks(x, voice.freq, t), peaks(y, voice.freq, t)
            # Gradually ignore peaks near the background or absent from the model.
            weight = np.clip((a-noise-6)/12, 0., 1.)*np.clip((b-level(y)+55)/15, 0., 1.)
            corrections.append(weight*np.clip(a-b-delta, -10., 10.))
        rows.append((voice, delta, corrections))
        print(case['id'], voice.vel, round(lag, 4), round(delta, 2), flush=True)
    offset = float(np.median([delta for _, delta, _ in rows]))
    anchors = tuple(PianoAnchor(v.pitch, v.vel, float(np.clip(delta-offset, -12, 12)), values)
                    for v, delta, values in rows)
    instrument = VoicedPiano(anchors=anchors, times=TIMES, voicing_amount=.75, balance_amount=.75)
    if attack_only:
        instrument = instrument.attack_only()
    output.write_text(json.dumps(dict(offset_db=offset, instrument=instrument.to_spec()), allow_nan=False)+'\n')


def describe(x, ear):
    result = {}
    audio = x*10**((-30-level(x))/20)
    for name, (start, end) in WINDOWS.items():
        frame = audio[round(start*SR):round(end*SR)]
        spectra = [abs(stft(frame, SR, nperseg=size)[2]) for size in (512, 2048)]
        f, power = welch(frame, SR, nperseg=2048)
        high = float(10*np.log10(1e-15+power[f > 4000].sum()/max(power.sum(), 1e-30)))
        vector = ear.embed_audio(frame, SR) if ear else None
        result[name] = (spectra, db(frame), high, vector)
    return result


def evaluate(cases, calibration, output, ear):
    candidate = build_instrument(calibration['instrument'])
    trained = {a.pitch for a in candidate.anchors}
    if any(c['pitch'] in trained for c in cases):
        raise ValueError('test key also used for fitting')
    rows = []
    for case in cases:
        x, background, v, lag = reference(case)
        row = dict(id=case['id'], pitch=v.pitch, velocity=v.vel, lag=lag, reference_db=level(x),
                   background_db=db(background), ring_snr=db(x[35280:59535])-db(background))
        target = describe(x, ear)
        for label, instrument in [('accepted', ACCEPTED), ('voiced', candidate)]:
            y = synth(instrument, v)
            error = level(y)+calibration['offset_db']-level(x)
            result = dict(level_error_db=error)
            for name, (spec, rms, high, vec) in describe(y, ear).items():
                ref, ref_rms, ref_high, ref_vec = target[name]
                sc = [np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-12) for a, b in zip(spec, ref, strict=True)]
                result[name] = dict(sc=float(np.mean(sc)), rms_db=rms-ref_rms, high_db=high-ref_high,
                                    mert=float(vec@ref_vec) if ear else None)
            row[label] = result
        row['balance_only_db'] = row['accepted']['level_error_db'] + candidate.correction(v.pitch, v.vel)[0]
        rows.append(row)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(row['id'], round(row['accepted']['level_error_db'], 2),
              round(row['voiced']['level_error_db'], 2), flush=True)


def demo(instrument):
    """Original eight-bar miniature with a rising middle and a quiet reprise."""
    events = []
    bass = [(50, 57, 61), (49, 57, 64), (47, 54, 62), (43, 50, 59),
            (40, 47, 55), (45, 52, 61), (50, 57, 64), (38, 45, 54)]
    right = [
        [(74, 1.5), (76, .5), (78, 1)],
        [(81, 1.), (78, .5), (76, .5), (73, 1)],
        [(74, 1.5), (78, .5), (81, 1)],
        [(83, 2.), (81, .5), (79, .5)],
        [(78, .5), (79, .5), (83, 1.), (86, 1.)],
        [(85, 1.5), (81, .5), (76, 1.)],
        [(74, 1.5), (76, .5), (78, .5), (76, .5)],
        [(74, 2.85)],
    ]
    for bar, (chord, line, strength) in enumerate(zip(bass, right, [.51, .45, .54, .62, .72, .6, .45, .36],
                                                      strict=True)):
        at = 3*bar
        for i, pitch in enumerate(chord):
            # Keep the low hand behind the treble line in both A/B renders.
            left = Note(pitch, 2.86-.5*i, strength*(.79, .56, .64)[i]).param(source_gain_db=-13.)
            events.append((at+.5*i, left))
        cursor = 0.
        for pitch, length in line:
            vel = strength*(1.04 if cursor == 0 else .81 if length < 1 else .96)
            events.append((at+cursor+.018, Note(pitch, length*.95, vel)))
            cursor += length
    return Song(Track('piano', instrument)(place(events, length=24)), bpm=87, meter='3/4',
                tempo=[(0, 87), (6, 90), (12, 94), (15, 86), (18, 83), (20, 72), (21, 65)],
                sample_rate=SR, seed=271, title='Porcelain sky', loudness=-24)


if __name__ == '__notes__':
    source = os.environ.get('NOTES_PIANO_VOICING')
    song = demo(build_instrument(json.loads(Path(source).read_text())['instrument']) if source else ACCEPTED)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('--evaluate', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--attack-only', action='store_true', help='fit only the short attack without level correction')
    args = parser.parse_args()
    if args.attack_only and args.evaluate:
        parser.error('--attack-only is a fit option, evaluate the resulting calibration directly')
    cases = json.loads(args.manifest.read_text())
    if args.evaluate:
        ear = None
        if args.checkpoint:
            import torch

            torch.set_num_threads(2)
            ear = MertEar(args.checkpoint)
        evaluate(cases, json.loads(args.calibration.read_text()), args.evaluate, ear)
    else:
        fit(cases, args.calibration, attack_only=args.attack_only)
