"""Calibrate register-dependent post-key damping on short, isolated MAPS notes.

Measure the played note against its own early level. Only scalar delay,
attenuation and register controls are fitted. No audio or measured phases
are returned to the instrument.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes import Piano
from notes.engine import RenderContext, Voice, read_wav
from notes.performance import read_midi_performance
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt

SR = 44100
CTX = RenderContext(SR, 60)
TIME = np.arange(.01, 1.01, .01)
# A single smoothed interval per centre, 40 ms wide.
LEFT = np.maximum(0, np.rint((TIME-.02)*SR).astype(int))
RIGHT = np.rint((TIME+.02)*SR).astype(int)


def read(case):
    paths = []
    for key in ('wav', 'midi'):
        item = case[key]
        path = Path(item['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'wrong input hash for {path.name}')
        paths.append(path)
    event = read_midi_performance(paths[1])
    if len(event.notes) != 1:
        raise ValueError('expected one isolated note')
    note = event.notes[0]
    if (note.pitch != case['pitch'] or note.damper_truncated
            or bool(case['state']) != (note.offset-note.key_offset > .1)):
        raise ValueError(f'unexpected pedal or note label {case["id"]}')
    signal, sr = read_wav(paths[0])
    x = signal.mean(0)
    if sr != SR or len(x) < (note.onset+1.1)*sr or not np.isfinite(x).all():
        raise ValueError('invalid acoustic reference')
    return x, event


def band(x, hz):
    filt = butter(3, [max(20., hz*.78), min(7000., hz*4.5)], fs=SR, btype='bandpass', output='sos')
    return sosfiltfilt(filt, x)


def curve(x):
    power = np.r_[0., np.cumsum(x*x)]
    env = (power[RIGHT]-power[LEFT])/(RIGHT-LEFT)
    return 10.*np.log10(1.e-16+env)


def anchor(x):
    return float(10.*np.log10(1.e-16+np.mean(x[round(.015*SR):round(.055*SR)]**2)))


def observe(c):
    x, event = read(c)
    note = event.notes[0]
    hz = 440.*2**((note.pitch-69)/12.)
    start = round(note.onset*SR)
    target = band(x, hz)
    background = target[start-round(.18*SR):start-round(.075*SR)]
    ref = target[start:]
    floor = 10.*np.log10(1.e-16+np.mean(background**2))-anchor(ref)
    voice = Voice(hz, note.pitch, 1.1, note.velocity/127., {})
    generated = Piano(model='hammer_damped').voice(voice, CTX, np.random.default_rng(42))
    y = band(generated, hz)
    return dict(pitch=note.pitch, state=c['state'], key=note.key_offset-note.onset, off=note.offset-note.onset,
                vel=note.velocity, floor=float(floor), target=(curve(ref)-anchor(ref)).tolist(),
                free=(curve(y)-anchor(y)).tolist())


def fit(rows):
    pitch, state, off = (np.array([r[k] for r in rows])[:, None] for k in ('pitch', 'state', 'off'))
    a, b = (np.stack([r[k] for r in rows]) for k in ('target', 'free'))
    floor = np.clip(np.array([r['floor'] for r in rows])[:, None]+8., -48., -15.)
    use = TIME >= .06
    keys = [25., 45., 60., 72., 86.]

    def cost(p, boundary):
        # T60 reduction for complete felt contact. Faster initial attenuation,
        # followed by a much smaller residual as the contact settles.
        time = np.maximum(0., TIME-off-np.where(state, p[1], p[0]))
        exposure = time+.012*np.expm1(-time/.012)
        loss = exposure*np.interp(pitch, keys, p[2:7])
        gain = (1.-p[7])*10.**(-loss/20.)+p[7]*10.**(-loss*p[8]/20.)
        db = np.where(pitch < boundary, 20.*np.log10(gain), 0.)
        difference = np.maximum(b+db, floor)-np.maximum(a, floor)
        return difference[:, use].ravel()

    alternatives = []
    for boundary in (83, 86, 89, 93, 98, 109):
        sol = least_squares(cost, [.034, .01, 65., 100., 160., 180., 230., .035, .28],
                            args=(boundary,), loss='soft_l1', f_scale=4., x_scale='jac',
                            bounds=([0., 0., *([30.]*5), .002, .10], [.085, .06, *([450.]*5), .2, .85]))
        alternatives.append(dict(boundary=boundary, params=sol.x.tolist(), cost=float(sol.cost),
                                 success=bool(sol.success), mae=float(np.mean(abs(sol.fun)))))
    return sorted(alternatives, key=lambda a: a['cost'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    cases = json.loads((args.folder/'fit.json').read_text())
    if (len({c['wav']['sha256'] for c in cases}) != len(cases)
            or not cases or any(c['role'] != 'fit' for c in cases)):
        raise ValueError('distinct calibration notes required')
    rows = [observe(c) for c in cases]
    opts = fit(rows)
    for result in opts:
        print(result['boundary'], round(result['mae'], 3), np.round(result['params'], 4))
    data = dict(training=[r['wav']['sha256'] for r in cases], options=opts, observations=rows)
    (args.folder/'fit-results.json').write_text(json.dumps(data, indent=2, allow_nan=False))
