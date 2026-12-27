"""Independent drive-stage tests with paired and fully synthesized inputs.

Use a separate JSON manifest of additional EGFxSet strokes and the three
fit outputs of pedal_audit.py. Only frequency is estimated from the dry
recording for the string control. The oscillator, excitation and all filter
states are procedural. The analysis ends at line level before any speaker.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import Cabinet, ElectricGuitar, PedalDrive
from notes.ears import MertEar
from notes.ears.note_profile import profile_note
from notes.engine import Voice
from pedal_audit import CTX, SR, audio, compare, features
from scipy.signal import butter, sosfilt

NAMES = {'TubeScreamer': 'overdrive', 'BluesDriver': 'crunch', 'RAT': 'distortion'}


def electric(case, frequency):
    geometry = {'Bridge': (.06, .04), 'Neck': (.27, .04)}
    position, width = geometry[case['pickup']]
    guitar = ElectricGuitar(amplified=False, fretting=True, pickup=case['pickup'].lower(),
                            pickup_position=position, pickup_width=width, pickup_q=.7, level=.30)
    v = Voice(frequency, case['pitch'], 3.2, .75, {'string': case['string']})
    source = guitar.voice(v, CTX, np.random.default_rng(271))
    return guitar.inserts()[0].process(source[None], CTX)[0]


def sensitivity(x, pedal):
    """Numerical convergence at the same input level and with the same cabinet."""
    # Vary only the nonlinear stage's sample rate, never the outer filters.
    x = x[:round(.4*SR)][None]

    def simulate(factor, integrated):
        out = replace(pedal, integrated=integrated)._process(x, CTX, factor=factor)
        cab = Cabinet().process(out, CTX)
        return sosfilt(butter(3, [80., 6000.], fs=SR, btype='bandpass', output='sos'), cab)[0, 2400:-1200]

    gold = simulate(64, False)
    return {name: float(20*np.log10(1e-14+np.linalg.norm(simulate(rate, smooth)-gold)/np.linalg.norm(gold)))
            for name, rate, smooth in [('stock4', 4, False), ('integrated4', 4, True), ('stock16', 16, False)]}


def audit(cases, settings, output, ear=None):
    rows = []
    used = {h for spec in settings.values() for k in ('dry_hashes', 'wet_hashes') for h in spec[k]}
    for c in cases:
        for folder in ('Clean', *NAMES):
            digest = c[folder]['sha256']
            if digest in used:
                raise ValueError('duplicate or training file')
            used.add(digest)
        clean = audio(c['Clean'])
        nominal = 440.*2**((c['pitch']-69)/12.)
        pitch = profile_note(clean[:SR], SR, nominal, harmonics=8, partial_mode='tracked', analysis_window=.12)
        hz = pitch.f0 if pitch.frequency_supported else nominal
        source = electric(c, hz)
        for folder, preset in NAMES.items():
            setup = settings[folder]
            if setup['effect'] != folder:
                raise ValueError('incorrect calibration')
            pedal = PedalDrive.preset(preset)
            spec = {**setup, 'pedal': pedal.to_spec()}
            y = audio(c[folder])
            ref = features(y)
            vec = ear.embed_audio(y[:3*SR], SR) if ear else None
            row = dict(id=c['id'], pickup=c['pickup'], pitch=c['pitch'], hz=float(hz),
                       supported=bool(pitch.frequency_supported), stage=preset)
            for name, x in [('real', clean), ('synthetic', source)]:
                row[name] = {m: compare(x, m, spec, ref, vec, ear) for m in ('stock', 'tuned', 'pedal')}
            row['convergence'] = sensitivity(source, pedal)
            rows.append(row)
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(c['id'], 'tuned' if pitch.frequency_supported else 'nominal', round(hz, 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('settings', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    params = {name: json.loads((args.settings/(name+'.json')).read_text()) for name in NAMES}
    ear = None
    if args.checkpoint:
        import torch

        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    audit(json.loads(args.manifest.read_text()), params, args.output, ear)
