"""Dry vs pedal pairs on isolated MAPS notes, including equal-energy controls.

Each pair has one normal and one long hold, opposite sustain and the same
nominal dynamic. Use the actual MIDI velocity of each file. Only the first
1.9 seconds enter the comparison, before either key release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from notes import Note, Piano, Reverb, Song, Track
from notes.ears import MertEar, check_note_onset, keyboard_energy
from notes.engine import RenderContext, Voice, read_wav
from notes.engine.dsp import stable_seed
from notes.engine.mixer import _render_voices
from notes.engine.sympathetic import StringBank
from notes.performance import read_midi_performance

SR = 44100
N = round(1.9*SR)
BASE = Piano(model='hammer_damped', ring_method='blocks', damper_model='felt')
SEED = 483
CTX = RenderContext(SR, 60., seed=SEED)
TIMES = ((.15, 1.8), (.055, .775), (1.05, 1.77))
GAIN_GRID = (0., .0625, .125, .25, .375, .5, .75, 1., 1.5, 2.)


def validate(cases, role, prior):
    if not cases or len(set(c['pitch'] for c in cases))*2 != len(cases):
        raise ValueError('expected two performances per pitch')
    seen = set()
    for c in cases:
        key = c['pitch']
        if key in prior or c['role'] != role:
            raise ValueError('reused or incorrect split')
        group = [r for r in cases if r['pitch'] == key]
        if ({r['state'] for r in group} != {0, 1} or {r['style'] for r in group} != {'NO', 'LG'}
                or len({r['dynamic'] for r in group}) != 1):
            raise ValueError('unmatched key, dynamic or pedal state')
        for field in ('midi', 'wav'):
            digest = c[field]['sha256']
            if digest in seen:
                raise ValueError('duplicate file')
            seen.add(digest)


def recording(case):
    paths = []
    for key in ('wav', 'midi'):
        item = case[key]
        path = Path(item['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('reference integrity failure')
        paths.append(path)
    event = read_midi_performance(paths[1])
    note = event.notes[0]
    controls = [c.value for c in event.controls if c.number == 64 and c.channel == note.channel
                and c.time <= note.onset]
    down = bool(controls and controls[-1] >= 64)
    if (len(event.notes) != 1 or note.pitch != case['pitch'] or note.key_offset-note.onset < 1.9
            or down != bool(case['state']) or any(c.number == 64 and note.onset < c.time < note.onset+1.9
                                                and (c.value >= 64) != down for c in event.controls)):
        raise ValueError('not a single held note with constant pedal state')
    x, sr = read_wav(paths[0])
    if sr != SR:
        raise ValueError('unexpected sample rate')
    audio = x.mean(0)
    onset = check_note_onset(audio, sr, 440.*2**((note.pitch-69)/12.), note.onset)
    start = round(note.onset*sr)
    return audio[start:start+N], note, onset


def synth(note, shifted=False, check=False):
    """Expose the linear wet contribution of the actual track path for fitting."""
    score = Song(Track('p', BASE)(Note(note.pitch, 2., note.velocity/127.)), bpm=60,
                 sample_rate=SR, seed=SEED, loudness=None).compile()
    src = score.events[0]
    rng_seed = stable_seed(SEED, 'p', str(src.time), src.pitch, 0)
    hz = 440.*2.**((src.pitch-69.)/12.)
    v = Voice(hz, src.pitch, 2., src.vel, {})
    dry = BASE.voice(v, CTX, np.random.default_rng(rng_seed))[:N]
    receiver = replace(CTX, a4=440.*2**(.5/12.)) if shifted else CTX
    inst = replace(BASE, sympathetic=1.)
    bank = StringBank(inst, score.events, ((0, 1.),), score.tempo_map(), receiver, N, 0)
    bank.excite(0, note.pitch, dry, rng_seed)
    wet = bank.render()
    if check and not shifted:
        actual = _render_voices(inst, score.events, score.tempo_map(), CTX, N, 'p', sustain_pedal=((0, 1.),))
        np.testing.assert_array_equal(actual, dry+wet)
    return dry, wet


def features(y, key):
    return [keyboard_energy(y, SR, key, start=a, end=b) for a, b in TIMES]


def cost(y, ref):
    # Fit the spill level and keyboard contrast with equal weight. The
    # excess and held-note duration metrics are independent diagnostics.
    return float(np.mean([abs(u.center_db-v.center_db)+abs(u.contrast_db-v.contrast_db)
                          for u, v in zip(y, ref, strict=True)]))


def fit(cases):
    validate(cases, 'fit', set())
    scores = []
    for case in cases:
        if not case['state']:
            continue
        x, note, check = recording(case)
        dry, wet = synth(note, check=not scores)
        ref = features(x, note.pitch)
        row = dict(id=case['id'], usable=check.usable, pitch=note.pitch, cost=[])
        for gain in GAIN_GRID:
            row['cost'].append(cost(features(dry+gain*wet, note.pitch), ref))
        scores.append(row)
        print('fit', len(scores), case['id'], flush=True)
    mean = np.mean([r['cost'] for r in scores], axis=0)
    return dict(training=sorted(set(r['pitch'] for r in cases)), records=scores,
                gains=GAIN_GRID, mean=mean.tolist(), chosen=GAIN_GRID[int(np.argmin(mean))])


def norm(y, magnitude):
    size = np.linalg.norm(y)
    if size < 1.e-16:
        raise ValueError('silent control signal')
    return y*(magnitude/size)


def evaluate(cases, settings, output, ear):
    validate(cases, 'test', set(settings['training']))
    gain = settings['chosen']
    results = []
    for case in cases:
        x, note, check = recording(case)
        dry, wet = synth(note, check=not results)
        sources = {'reference': x, 'base': dry}
        if case['state']:
            level = np.linalg.norm(wet)*gain
            room = Reverb(size=.72, mix=1., damp=.5, predelay=.012, dry=0.).process(dry[None], CTX).mean(0)
            _, shifted = synth(note, shifted=True)
            sources.update(room=dry+norm(room, level), shifted=dry+norm(shifted, level), strings=dry+gain*wet)
        row = dict(id=case['id'], velocity=note.velocity, key=note.pitch, state=case['state'],
                   style=case['style'], onset=asdict(check))
        ref = ear.embed_audio(x, SR) if ear else None
        for key, signal in sources.items():
            f = features(signal, note.pitch)
            obj = [{k: getattr(frame, k) for k in ('center_db', 'contrast_db', 'excess_db')} for frame in f]
            row[key] = dict(frames=obj, times=TIMES)
            if key != 'reference':
                row[key]['relative_wet'] = float(np.linalg.norm(signal-dry)/np.linalg.norm(dry))
                if ear:
                    row[key]['mert'] = float(ear.embed_audio(signal, SR)@ref)
        results.append(row)
        output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
        print('test', len(results), case['id'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    settings_path = args.folder/'gain.json'
    if args.fit:
        params = fit(json.loads((args.folder/'fit.json').read_text()))
        print('mean', np.round(params['mean'], 3), 'selected', params['chosen'])
        settings_path.write_text(json.dumps(params, indent=2, allow_nan=False)+'\n')
    else:
        ear = None
        if args.checkpoint:
            import torch
            torch.set_num_threads(2)
            ear = MertEar(args.checkpoint)
        evaluate(json.loads((args.folder/'test.json').read_text()), json.loads(settings_path.read_text()),
                 args.folder/'results.json', ear)
