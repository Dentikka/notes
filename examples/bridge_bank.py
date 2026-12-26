"""Fit a numeric pitch/touch grid or evaluate it against a physical bridge guitar.

The fit manifest contains id, path, sha256, pitch, velocity, f0_prior, optionally
analysis_start (in seconds). The evaluation manifest additionally needs string
(1 for the high E). Use separate recordings and disjoint pitches for evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import (
    AcousticGuitar,
    ElectricGuitar,
    Note,
    Rest,
    Song,
    SpectralBank,
    SpectralGuide,
    SpectralTone,
    Track,
    cat,
)
from notes.ears import MertEar, load, spectral_profile
from notes.ears.note_profile import profile_note
from notes.engine import RenderContext, Voice, build_instrument, write_wav
from scipy.signal import stft

SR = 44100
WINDOWS = {'attack': (0., .14), 'early': (.14, .8), 'late': (2., 3.)}


def read(case):
    path = Path(case['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
        raise ValueError(f'wrong input hash for {path.name}')
    start = case.get('analysis_start', 0.)
    return load(path, sr=SR, start=start, end=start+4.).mean(0)


def fit(cases, output, *, acoustic=False):
    groups = {}
    length = round((3.25 if acoustic else 4.)*SR)
    for case in cases:
        audio = read(case)[:length]
        if len(audio) != length:
            raise ValueError(f"need a full {length/SR:g}-second anchor for {case['id']}")
        profile = spectral_profile(audio, SR, case['f0_prior'], pitch=case['pitch'],
                                   demod_boundary='zero', noise_estimator='power_fit', cap_noise_energy=True)
        groups.setdefault(case['velocity'], []).append(profile)
        print(case['id'], round(profile.reference_hz, 3), len(profile.ratios), flush=True)
    velocities = tuple(sorted(groups))
    layers = tuple(tuple(sorted(groups[v], key=lambda p: p.pitch)) for v in velocities)
    bank = SpectralBank(layers=layers, velocities=velocities, program=25 if acoustic else 30,
                        velocity_power=1.7 if acoustic else .8, level=3., independent_pitches=acoustic)
    output.write_text(json.dumps(bank.to_spec(), allow_nan=False)+'\n')


def bridge():
    return ElectricGuitar(drive=.65, tone=.5, level=.5, fretting=True,
                          pickup_position=.06, pickup_width=.04, pickup_q=.7)


def steel(*, modal=False):
    settings = dict(model='modal', pick_position=.08, brightness=1., treble_decay=1.5,
                    prompt_decay=.7, pick_noise=.3) if modal else {}
    return AcousticGuitar(fretting=True, body_sampling='fixed', **settings)


def steel_sources(bank, v, seed, *, dynamics=False):
    ctx = RenderContext(SR, 60)

    def render(instrument):
        x = instrument.voice(v, ctx, np.random.default_rng(seed))
        for fx in instrument.inserts():
            x = fx.process(x[None], ctx).mean(0)
        return x

    fixed = replace(bank, formant_mix=.8)
    target = render(fixed)
    if not dynamics:
        yield 'power', render(bank)
        yield 'fixed_hz', target
    effect = SpectralGuide(bank=fixed)
    for label, instrument in [('waveguide', steel()), ('modal', steel(modal=True))]:
        wave = render(instrument)
        yield label, wave
        guide = np.pad(target[:len(wave)], (0, max(0, len(wave)-len(target))))
        yield 'guided_'+label, effect.process(wave[None], ctx, guide=guide[None])[0]
        if dynamics:
            follow = replace(effect, level_amount=.5)
            yield 'dynamic_'+label, follow.process(wave[None], ctx, guide=guide[None])[0]


def sources(bank, v, seed, *, detail=False, guided=False):
    from reference_rock_guitar import cabinet_correction

    ctx = RenderContext(SR, 60)
    guitar = bridge()
    wave = guitar.voice(v, ctx, np.random.default_rng(seed))
    for fx in guitar.inserts():
        wave = fx.process(wave[None], ctx).mean(0)
    yield 'amp', wave
    amp = wave
    for fx in cabinet_correction():
        wave = fx.process(wave[None], ctx).mean(0)
    yield 'corrected', wave
    if guided:
        guide = bank.voice(v, ctx, np.random.default_rng(seed))
        for fx in bank.inserts():
            guide = fx.process(guide[None], ctx).mean(0)
        yield 'bank', guide
        if len(guide) < len(wave):
            guide = np.pad(guide, (0, len(wave)-len(guide)))
        effect = SpectralGuide(bank=bank)
        for label, carrier in [('guided', amp), ('corrected_guided', wave)]:
            yield label, effect.process(carrier[None], ctx, guide=guide[None, :len(carrier)])[0]
        return
    row = min(range(len(bank.velocities)), key=lambda i: abs(bank.velocities[i]-v.vel))
    anchor = min(bank.layers[row], key=lambda p: abs(p.pitch-v.pitch))
    nearest = SpectralTone(profile=anchor, level=bank.level, velocity_power=bank.velocity_power)
    fixed = replace(bank, formant_mix=.8)
    if detail:
        filtered = replace(fixed, output_lowpass=5200.)
        variants = [('fixed_hz', fixed), ('filtered', filtered), ('paired', replace(filtered, unison_gain=.2))]
    else:
        variants = [('nearest', nearest), ('power', bank), ('fixed_hz', fixed)]
    for label, instrument in variants:
        wave = instrument.voice(v, ctx, np.random.default_rng(seed))
        for fx in instrument.inserts():
            wave = fx.process(wave[None], ctx).mean(0)
        yield label, wave


def normalized(x):
    level = np.sqrt(np.mean(x[4410:13230]**2))
    if not np.isfinite(level) or level < 1e-8:
        raise ValueError('silent or invalid normalization interval')
    return x*(.02/level)


def features(x, ear):
    spectra = [abs(stft(x, SR, nperseg=n, noverlap=n//2)[2]) for n in (512, 2048)]
    power = np.square(spectra[-1]).sum(axis=1)
    hz = np.fft.rfftfreq(2048, 1/SR)
    edge = 10*np.log10(1e-16+power[(hz >= 2500) & (hz < 6000)].sum()/power.sum())
    return spectra, edge, ear.embed_audio(x, SR) if ear else None


def evaluate(cases, bank, output, ear=None, *, detail=False, guided=False, acoustic=False, dynamics=False):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, case in enumerate(cases):
        x = read(case)
        if len(x) < .9*SR:
            raise ValueError('need at least .9 s for pitch measurement')
        measured = profile_note(x[:round(.9*SR)], SR, case['f0_prior'], harmonics=2,
                                partial_mode='tracked', analysis_window=.12)
        row = dict(id=case['id'], pitch=case['pitch'], onset=measured.onset,
                   support=float(np.mean(measured.pitch_tracking_valid)), hz=measured.f0)
        rows.append(row)
        if not measured.frequency_supported or abs(1200*np.log2(measured.f0/case['f0_prior'])) > 50:
            row['rejected'] = 'unsupported pitch'
            print(case['id'], 'unsupported pitch', flush=True)
            continue
        v = Voice(measured.f0, case['pitch'], len(x)/SR, case['velocity'], {'string': case['string']})
        ref = normalized(x)
        signals = {}
        seed = case.get('seed', 271)
        variants = (steel_sources(bank, v, seed, dynamics=dynamics) if acoustic else
                    sources(bank, v, seed, detail=detail, guided=guided))
        for label, wave in variants:
            y = normalized(wave)
            signals[label] = y
            gain = min(1., .89/max(float(abs(y).max()), 1e-12))
            write_wav(output/f'{i:02d}-{label}.wav', np.stack([y, y])*gain, SR, bits=24)
        for window, (start, end) in WINDOWS.items():
            sl = slice(round(start*SR), round(end*SR))
            if len(x) < sl.stop or np.sqrt(np.mean(ref[sl]**2)) < .02*10**(-45/20):
                row[window] = None
                continue
            target, edge, embedding = features(ref[sl], ear)
            row[window] = {}
            for label, y in signals.items():
                spectra, band, vector = features(y[sl], ear)
                sc = [np.linalg.norm(a-b)/np.linalg.norm(a) for a, b in zip(spectra, target, strict=True)]
                row[window][label] = dict(sc=float(np.mean(sc)), edge_db=float(band-edge),
                                          rms_db=float(10*np.log10(np.sum(y[sl]**2)/np.sum(ref[sl]**2))),
                                          mert=float(embedding@vector) if ear else None)
        print(case['id'], round(measured.f0, 3), round(measured.onset, 4), flush=True)
        (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


def demo(instrument, effects=()):
    # Original single-note line, same events and accent pattern on both voices.
    def pick(pitch, beats, vel, string):
        return Note(pitch, beats, vel).param(string=string)

    phrase = cat(
        pick(45, .75, .83, 5), pick(48, .25, .48, 5), pick(52, 1.5, .76, 4).vibrato(.12),
        Rest(.25), pick(50, .5, .55, 4), pick(48, .75, .68, 5),
        pick(47, .5, .61, 5), pick(50, .5, .71, 4), pick(55, 1.75, .87, 3).bend(2., .21, .14),
        Rest(.25), pick(55, .5, .59, 3), pick(52, .5, .48, 4),
        pick(57, .75, .8, 3).slide(-2., .065), pick(60, .25, .58, 2),
        pick(62, 1.5, .86, 2).vibrato(.16, 5., .21), pick(60, .5, .68, 2),
        pick(57, .5, .62, 3), pick(55, .5, .48, 3),
        pick(52, .75, .72, 4), pick(50, .25, .49, 4), pick(48, .5, .68, 5),
        pick(45, 2.25, .82, 5).vibrato(.1, 4.7, .31), Rest(.25))
    return Song(Track('lead', instrument, fx=effects)(phrase), bpm=92, loudness=-24, seed=271,
                title='Copper arc', sample_rate=SR)


if __name__ == '__notes__':
    # The notes render CLI loads this file with the __notes__ run name.
    path = os.environ.get('NOTES_BRIDGE_BANK')
    bank = build_instrument(json.loads(Path(path).read_text())) if path else None
    if bank and os.environ.get('NOTES_BRIDGE_GUIDE') == '1':
        song = demo(bridge(), (SpectralGuide(bank=bank),))
    else:
        song = demo(bank or bridge())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('bank', type=Path)
    parser.add_argument('--evaluate', type=Path, help='output directory, skips fitting')
    parser.add_argument('--checkpoint', type=Path, help='optional local MERT checkpoint')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--detail', action='store_true', help='compare output filtering and unison')
    modes.add_argument('--guided', action='store_true', help='compare guided and ordinary amp chains')
    modes.add_argument('--acoustic', action='store_true', help='steel-string bank with independent pitch axes')
    parser.add_argument('--dynamics', action='store_true', help='test half-strength guide dynamics on steel strings')
    args = parser.parse_args()
    if args.dynamics and not (args.acoustic and args.evaluate):
        parser.error('--dynamics requires --acoustic and --evaluate')
    cases = json.loads(args.manifest.read_text())
    if args.evaluate:
        ear = None
        if args.checkpoint:
            import torch

            torch.set_num_threads(2)
            ear = MertEar(args.checkpoint)
        spec = json.loads(args.bank.read_text())
        if spec.get('type') != 'spectral_bank':
            raise ValueError('expected a spectral bank')
        evaluate(cases, build_instrument(spec), args.evaluate, ear, detail=args.detail, guided=args.guided,
                 acoustic=args.acoustic, dynamics=args.dynamics)
    else:
        fit(cases, args.bank, acoustic=args.acoustic)
