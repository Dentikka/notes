"""Reproduce the SteelGuitar calibration and blind-pitch spectral comparison.

Use the WAV edition of Meta Steel Guitar v1.0.1 (CC0), from
https://github.com/facebookincubator/Meta-open-sound/releases/tag/meta-steel-guitar-v1.0.1
Only numeric descriptors are saved. The chord proxy adds isolated-note
powers, without ever mixing reference waveforms. The 95% resampling
intervals cluster all string and velocity observations by MIDI pitch.
"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from notes import AcousticGuitar, SteelGuitar
from notes.engine.base import RenderContext, Voice
from notes.engine.steel import FRONT, PRESSURE, RATE, STIFFNESS, TOUCH, basis
from scipy.io import wavfile

D: Path
DIGEST = 'c48be95e9caf6eea324e6f60022b118b5097537765243b243dbd7af0a4952928'
TEST = {43, 45, 47, 48, 52, 55, 57, 60, 64, 67, 69, 71, 73, 75, 77, 79, 81, 83}
SR = 48000
T = np.array([.055, .155, .315, .61, 1.03, 1.58])
H = np.arange(1, 49)
V = TOUCH


def db(x):
    return 20*np.log10(np.maximum(1e-8, x))


def rms(x, axis=0):
    return np.sqrt(np.mean(x*x, axis=axis))


def onset(x):
    y = rms(x[:SR//2].reshape(-1, 48), 1)
    return np.argmax(y > y.max()*.045)*48


def measure(x, midi):
    x = x[onset(x):]
    f0 = 440*2**((midi-69)/12)
    out = []
    for t in T:
        i = int(t*SR)
        y = x[i-2400:i+2400]
        amp = abs(np.fft.rfft(np.hanning(len(y))*y, 32768))*4/len(y)
        f = np.fft.rfftfreq(32768, 1/SR)

        def peaks(freq, width, f=f, amp=amp):
            table = np.rint(freq[:, None]/f[1]).astype(int)+np.arange(-int(width/f[1]), int(width/f[1])+1)
            table = np.clip(table, 1, len(f)-2)
            loc = table[np.arange(len(freq)), np.argmax(amp[table], axis=1)]
            a, b, c = db(amp[loc-1]), db(amp[loc]), db(amp[loc+1])
            delta = np.clip(.5*(a-c)/np.minimum(a+c-2*b, -.00001), -.5, .5)
            return b-.25*(a-c)*delta, f[loc]+f[1]*delta

        _, est = peaks(np.array([f0]), .06*f0+5)
        level, freq = peaks(H*est[0], min(.35*f0, 130.))
        out.append([level, freq])
    return np.array(out)


def read(split):
    rows = [v for v in json.loads((D/'steel-index.json').read_text()) if v['split'] == split]
    with zipfile.ZipFile(D/'steel-v1.0.1.zip') as archive:
        for r in rows:
            sr, x = wavfile.read(io.BytesIO(archive.read(r['member'])))
            assert sr == SR
            yield r, x[:2*SR].mean(axis=1)/2**31


def solve(rows, partials):
    s, p, layer, fret = rows.T
    fundamental = 440*2**((p-69)/12)
    limit = (H*fundamental[:, None] < 10500) & (H[None, :] <= 34)
    limit &= (STIFFNESS[s-1][:, None]*2**(fret[:, None]/6)*H**3 < .68)
    ii, kk = np.where(limit)
    h = H[kk]
    freq = fundamental[ii]*h
    layers = np.array(V)[layer[ii]-1]
    vol, rate, front = basis(s[ii]-1, fret[ii], fundamental[ii], h, layers)
    # Condition on harmonic order. Roll off the confidence of faint modes
    # rather than discarding soft strikes and preferentially fitting loud ones.
    y = partials[ii, :, 0, kk]
    designs = [np.column_stack((vol, -(t-T[0])*rate, (np.exp(-t/.16)-np.exp(-T[0]/.16))*front)) for t in T]
    x = np.concatenate(designs)
    scale = np.maximum(.11, np.minimum(1., (y[:, :1]+98)/33))
    w = scale*np.minimum(1., 3./h[:, None])**.8
    w = w*np.clip((115+y)/24, .04, 1.)
    w *= np.clip((118+y[:, :1]-(T-T[0])*(9+freq[:, None]*.005))/22, 0., 1.)
    w = w.T.flatten()
    target = y.T.flatten()
    reg = np.diag(np.r_[np.full(vol.shape[1], .45), np.full(rate.shape[1], 1.), np.full(front.shape[1], 3.)])
    coef = np.zeros(x.shape[1])
    for step in range(10):
        weights = w if not step else w/np.hypot(1., (x@coef-target)/5.)
        lhs = x.T*weights
        coef = np.linalg.solve(lhs@x+reg, lhs@target)
    return np.split(coef, [vol.shape[1], vol.shape[1]+rate.shape[1]])


EDGES = [60, 130, 230, 380, 600, 900, 1400, 2100, 3100, 4600, 6700, 9700, 14000]
TIMES = [(0, 25), (25, 100), (100, 240), (260, 440), (550, 780), (940, 1140), (1350, 1650)]


def features(x):
    x = x[onset(x):]
    bands = []
    for a, b in TIMES:
        seg = x[48*a:48*b]
        win = np.hanning(len(seg))
        power = abs(np.fft.rfft(seg*win, 16384))**2*(2/(16384*(win@win)))
        bands.append(np.add.reduceat(power, np.rint(np.array(EDGES)*16384/SR).astype(int))[:-1])
    y = x[:4800]
    spec = abs(np.fft.rfft(y*np.hanning(len(y))))
    centroid = spec@np.fft.rfftfreq(len(y), 1/SR)/spec.sum()
    return np.array(bands), [centroid, db(rms(y)), db(np.max(abs(y))/rms(y)),
                              np.argmax(abs(y))/48, db(rms(x[:480])/rms(y))]


def synth(inst, row):
    pitch = row['pitch']
    ctx = RenderContext(sr=SR, bpm=100.)
    v = Voice(440*2**((pitch-69)/12), pitch, 1.8, V[row['layer']-1], {'string': row['string']})
    rng = np.random.default_rng(907+100*pitch+row['string']*10+row['layer'])
    x = inst.voice(v, ctx, rng)[None, :]
    for fx in inst.inserts():
        x = fx.process(x, ctx)
    return x[0]


def generate(split, name, model):
    rows, power, attack = [], [], []
    source = read(split) if model is None else (
        (r, synth(model, r)) for r in json.loads((D/'steel-index.json').read_text()) if r['split'] == split)
    for r, x in source:
        a, b = features(x)
        rows.append([r['string'], r['pitch'], r['layer']])
        power.append(a)
        attack.append(b)
    np.savez(D/f'{split}-{name}.npz', rows=rows, power=power, attack=attack)


def model_list():
    return {'ref': None, 'old': AcousticGuitar(fretting=True, body_sampling='fixed', damp_replucks=True),
            'touch': AcousticGuitar(fretting=True, body_sampling='fixed', damp_replucks=True, velocity_brightness=1.),
            'new': SteelGuitar()}


def shape(power):
    pressure = np.sqrt(power/power.sum(-1, keepdims=True))
    return np.maximum(-50., db(pressure))


def pairs(rows, width):
    by_key = {}
    for idx, row in enumerate(rows):
        by_key.setdefault(tuple(row[j] for j in width), []).append(idx)
    return list(by_key.values())


def statistics(which, split):
    from itertools import combinations

    with (np.load(D/f'{split}-ref.npz') as r, np.load(D/f'{split}-{which}.npz') as c,
          np.load(D/'train-ref.npz') as tr, np.load(D/f'train-{which}.npz') as tc):
        rows = r['rows']
        assert np.array_equal(rows, c['rows']) and np.array_equal(tr['rows'], tc['rows'])
        ref, cur = r['power'], c['power']
        a, b = r['attack'], c['attack']
        trim = np.median(tr['attack'][:, 1]-tc['attack'][:, 1])
    f, g = shape(ref), shape(cur)
    delta = abs(f-g).mean(axis=-1)
    def decay(x):
        loud = db(np.sqrt(x.sum(axis=2)))
        return loud[:, 2:]-loud[:, 1:2]
    def match(i, j):
        return np.mean(abs(f[i, 1:4]-g[j, 1:4]))
    string = [match(i, i)+match(j, j) < match(i, j)+match(j, i)
              for group in pairs(rows, (1, 2)) for i, j in combinations(group, 2)]
    group = np.array([sorted(v, key=lambda i: rows[i, 2]) for v in pairs(rows, (0, 1))])
    assert np.all(rows[group, 2] == [1, 2, 3])
    spread = np.log2(b[:, 0]/a[:, 0])
    level = b[:, 1]-a[:, 1]
    first, last = group[:, 0], group[:, 2]
    chord = []
    if split == 'test':
        ids = {tuple(t): i for i, t in enumerate(rows)}
        for pitches in ((48, 52, 55, 60, 64), (45, 52, 57, 60, 64)):
            for layer in (1, 2, 3):
                ix = [ids[5-i, p, layer] for i, p in enumerate(pitches)]
                x, y = shape(ref[ix].sum(0)), shape(cur[ix].sum(0))
                chord.append(float(np.mean(abs(x-y))))
    errors = dict(bands=delta.mean(1), onset_bands=delta[:, 0], held_bands=delta[:, 2:5].mean(1),
                  centroid_oct=abs(spread), first10_db=abs(b[:, 4]-a[:, 4]),
                  crest_db=abs(b[:, 2]-a[:, 2]), peak_ms=abs(b[:, 3]-a[:, 3]),
                  rms_db=abs(level+trim), decay_db=abs(decay(ref)-decay(cur)).mean(1),
                  dynamic_oct=abs(spread[last]-spread[first]), dynamic_db=abs(level[last]-level[first]))
    out = {k: round(float(np.mean(v)), 4) for k, v in errors.items()}
    out.update(trim_db=round(float(trim), 4), strings=[int(sum(string)), len(string)],
               centroid_hz=[int(np.median(b[rows[:, 2] == k, 0])) for k in (1, 2, 3)],
               chord_db=[round(v, 3) for v in chord])
    return out, errors


def summarize(split):
    stats = {}
    errors = {}
    for name in model_list():
        stats[name], errors[name] = statistics(name, split)
    # Bootstrap by pitch, preserving the dependence across layers and strings.
    rows = np.load(D/f'{split}-ref.npz')['rows']
    for baseline in ('old', 'touch'):
        diff = {}
        for label, e in errors['new'].items():
            pitch = rows[:, 1] if len(e) == len(rows) else rows[[v[0] for v in pairs(rows, (0, 1))], 1]
            group = [np.where(pitch == p)[0] for p in np.unique(pitch)]
            total = np.array([(e-errors[baseline][label])[ix].sum() for ix in group])
            count = np.array([len(ix) for ix in group])
            ix = np.random.default_rng(42).integers(len(group), size=(5000, len(group)))
            ranges = np.percentile(total[ix].sum(1)/count[ix].sum(1), [2.5, 97.5])
            diff[label] = np.round(ranges, 3).tolist()
        stats['new_vs_'+baseline] = diff
    (D/f'{split}-results.json').write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


def main():
    import argparse
    import hashlib
    import re

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='folder containing steel-v1.0.1.zip')
    parser.add_argument('--test', action='store_true', help='also score pitch-disjoint test notes')
    args = parser.parse_args()
    global D
    D = args.folder
    path = D/'steel-v1.0.1.zip'
    with path.open('rb') as raw:
        if hashlib.file_digest(raw, 'sha256').hexdigest() != DIGEST:
            raise ValueError('Expected the original Meta Steel Guitar v1.0.1 WAV archive')
    rows = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.endswith('.wav'):
                continue
            m = re.fullmatch(r'INSGuitarSteel_String(LowE|A|D|G|B|HighE)_Vel0([123])_([A-G]s?)(\d)_01.wav', name)
            string = ['HighE', 'B', 'G', 'D', 'A', 'LowE'].index(m[1])+1
            pitch = 12*(int(m[4])+1)+['C', 'Cs', 'D', 'Ds', 'E', 'F', 'Fs', 'G', 'Gs', 'A', 'As', 'B'].index(m[3])
            rows.append(dict(member=name, pitch=pitch, string=string, layer=int(m[2]),
                             fret=pitch-(64, 59, 55, 50, 45, 40)[string-1],
                             split='test' if pitch in TEST else 'train'))
    (D/'steel-index.json').write_text(json.dumps(rows, indent=2))
    ids, result = [], []
    for r, x in read('train'):
        result.append(measure(x, r['pitch']))
        ids.append([r['string'], r['pitch'], r['layer'], r['fret']])
    if len(ids) != 225:
        raise ValueError('unexpected calibration count')
    params = solve(np.array(ids), np.array(result))
    for value, expected in zip(params, (PRESSURE, RATE, FRONT), strict=True):
        np.testing.assert_allclose(value, expected, rtol=0., atol=.00006)
    print('Calibration reproduced from 225 plucks', flush=True)
    for split in (['train', 'test'] if args.test else ['train']):
        for name, model in model_list().items():
            print(split, name, flush=True)
            generate(split, name, model)
        summarize(split)


if __name__ == '__main__':
    main()
