"""Compare synthetic pickups and a shared amp on IDMT isolated strums and muted notes.

Manifest: list of {id, audio, annotation, audio_sha256, annotation_sha256}.
Input WAVs are measurement targets only. No audio is written. One input RMS
per performance, no per-note gain matching, time warping or onset adjustment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import ElectricGuitar, Song, SpectralBank, SpectralGuide, Track
from notes.ears import MertEar, load
from notes.ears.idmt import idmt_music
from notes.engine import RenderContext, build_instrument
from notes.engine.mixer import _render_voices
from scipy.signal import stft

SR = 44100
CTX = RenderContext(SR, 60, seed=271)


def checked(case, key):
    path = Path(case[key])
    if hashlib.sha256(path.read_bytes()).hexdigest() != case[key+'_sha256']:
        raise ValueError(f'wrong input hash for {path.name}')
    return path


def bank(path):
    inst = build_instrument(json.loads(path.read_text()))
    if not isinstance(inst, SpectralBank):
        raise ValueError('expected a spectral bank')
    return inst


def pressure(events, controls):
    if not any(e.param('palm_mute') for e in events):
        if len({e.param('string') for e in events}) != len(events) or float(events[-1].time-events[0].time) > .3:
            raise ValueError('expected a single strum')
        return events, 'chords'
    if (len(events) != 5 or not all(e.param('palm_mute') for e in events)
            or len({(e.pitch, e.param('string')) for e in events}) != 1):
        raise ValueError('expected five muted plucks on one string and fret')
    result = []
    for i, e in enumerate(events):
        # A proxy for pressure, interpolated from the two calibration pitches.
        decay = np.exp(np.interp(e.pitch, [50, 69], np.log([controls[f'{p}-{i}'] for p in (50, 69)])))
        result.append(replace(e, params=(*e.params, ('mute_decay', float(decay)))))
    return tuple(result), 'muted'


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def normalize(x):
    level = rms(x)
    if not np.isfinite(level) or level < 1e-8:
        raise ValueError('silent or invalid signal')
    return x/level


def features(y, ear):
    x = normalize(y)
    spectra = [abs(stft(x, SR, nperseg=n, noverlap=n//2)[2]) for n in (512, 2048)]
    power = np.square(spectra[-1]).sum(axis=1)
    hz = np.fft.rfftfreq(2048, 1/SR)
    edge = 10*np.log10(1e-16+power[(hz >= 2500) & (hz < 6000)].sum()/power.sum())
    frames = x[:len(x)//882*882].reshape(-1, 882)
    levels = 10*np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-6))
    return spectra, edge, levels, ear.embed_audio(x, SR) if ear else None


def compare(signals, ear):
    target, edge, levels, vector = features(signals['reference'], ear)
    output = {}
    for key, wave in signals.items():
        if key == 'reference':
            continue
        spectra, band, envelope, embedding = features(wave, ear)
        sc = [np.linalg.norm(a-b)/np.linalg.norm(b) for a, b in zip(spectra, target, strict=True)]
        output[key] = dict(sc=float(np.mean(sc)), edge_db=float(band-edge),
                           env_db=float(np.mean(abs(envelope-levels))),
                           mert=float(embedding@vector) if ear else None)
    return output


def audit(case, direct, distorted, controls, ear, *, bass=False):
    x = load(checked(case, 'audio'), sr=SR).mean(0)
    part = idmt_music(checked(case, 'annotation'))
    guitar = ElectricGuitar(drive=.65, tone=.5, level=.5, fretting=True, pickup_position=.06,
                            pickup_width=.04, pickup_q=.7, damp_replucks=True)
    score = Song(Track('guitar', guitar)(part), bpm=60, seed=CTX.seed, sample_rate=SR, loudness=None).compile()
    events, group = pressure(score.events, controls)
    first = CTX.samples(float(events[0].time))
    end = min(len(x), CTX.samples(float(max(e.end for e in events))+.1))
    if first >= end or len(x) < CTX.samples(float(events[-1].time)) + 2048:
        raise ValueError('annotation outside reference audio')
    region = slice(first, end)
    pickup, amp, cabinet = guitar.inserts()

    def voices(inst, sequence=events):
        return _render_voices(inst, sequence, score.tempo_map(), CTX, len(x), 'guitar', choke_source=guitar)[None]

    def shape(inst, wave):
        guide = voices(inst)
        for fx in inst.inserts():
            guide = fx.process(guide, CTX)
        return SpectralGuide(bank=inst).process(wave, CTX, guide=guide)

    di = pickup.process(voices(guitar), CTX)
    signals = {'reference': x[None], 'bridge': di, 'pre': shape(direct, di)}
    if group == 'muted':
        signals['fixed'] = pickup.process(voices(guitar, score.events), CTX)
        tilted = replace(guitar, mute_loss_tilt=.18)
        signals['loss'] = pickup.process(voices(tilted), CTX)
        signals['rise'] = pickup.process(voices(replace(guitar, mute_rise=.024)), CTX)
        signals['palm'] = pickup.process(voices(replace(tilted, mute_rise=.024)), CTX)
        signals['both'] = shape(direct, signals['palm'])
        if bass and events[0].pitch < 50:
            low = replace(tilted, mute_rise=.024, mute_reference_pitch=50.)
            signals['fundamental'] = pickup.process(voices(low), CTX)
    gains = {key: rms(wave[0, region]) for key, wave in signals.items()}
    row = dict(id=case['id'], group=group, pitch=[e.pitch for e in events], input_rms=gains)
    row['dry'] = compare({k: w[0, region] for k, w in signals.items()}, ear)
    for level in (.04, .1):
        processed = {k: cabinet.process(amp.process(w*(level/gains[k]), CTX), CTX)
                     for k, w in signals.items()}
        processed['post'] = shape(distorted, processed['bridge'])
        row[f'amp{round(level*100):02d}'] = compare({k: w[0, region] for k, w in processed.items()},
                                                  ear if level == .1 else None)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest', 'dry_bank', 'wet_bank', 'controls', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--bass', action='store_true', help='also extrapolate the muted fundamental below D3')
    args = parser.parse_args()
    ear = None
    if args.checkpoint:
        import torch

        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    direct = replace(bank(args.dry_bank), formant_mix=.8)
    distorted = bank(args.wet_bank)
    controls = json.loads(args.controls.read_text())['controls']
    rows = []
    for case in json.loads(args.manifest.read_text()):
        row = audit(case, direct, distorted, controls, ear, bass=args.bass)
        rows.append(row)
        print(row['id'], {k: round(v['sc'], 3) for k, v in row['amp10'].items()}, flush=True)
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
