"""Paired five-technique evaluation on isolated IDMT-SMT-Bass notes.

Use one gain match per take in the 100-300 ms interval. Compare a legacy
proxy, the new bass fixed at fingerstyle, and the same bass changing touch.
Pair tests use a second pass with equal tuning and a shared seed by key.
No recordings, phases or fitted note contours enter the instrument.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from notes import BassGuitar
from notes.ears import MertEar
from notes.engine import RenderContext, Voice, read_wav
from notes.engine.bass import OPEN, STYLES
from notes.engine.bass_profile import LIMITS, SIZE, validate_profile
from scipy.signal import butter, sosfilt, sosfiltfilt, stft, welch

SR = 44100
SPAN = round(1.35*SR)
CTX = RenderContext(SR, 60)
WINDOWS = {'attack': (0., .08), 'early': (.12, .5), 'tail': (.75, 1.35)}
VARIANTS = ('legacy', 'common', 'articulated')


def align(wave, *, threshold=.1):
    y = sosfiltfilt(butter(2, 25., fs=SR, btype='highpass', output='sos'), wave)
    frames = y[:len(y)//98*98].reshape(-1, 98)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    if not np.isfinite(rms).all() or rms.max() < 1e-8:
        raise ValueError('invalid audio or silence')
    i = max(0, int(np.argmax(rms > threshold*rms.max()))-1)*98
    return y[i:i+SPAN], i


def checked_wave(case):
    path = Path(case['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
        raise ValueError('incorrect reference hash')
    if (case['mode'] not in STYLES or not 1 <= case['string'] <= 4 or not 0 <= case['fret'] <= 12
            or OPEN[case['string']-1]+case['fret'] != case['pitch']):
        raise ValueError('inconsistent bass position')
    x, rate = read_wav(path)
    if rate != SR:
        raise ValueError('expected 44100 Hz')
    return x.mean(0)


def read(case, *, threshold=.1):
    return align(checked_wave(case), threshold=threshold)


def tuning(x, prior):
    # A quiet fundamental is common in thumb slaps. Require several
    # supported frames with energy near integer multiples of the prior.
    hz = np.fft.rfftfreq(65536, 1/SR)
    grid = prior*2**(np.arange(-70., 71.)/1200)
    estimates = []
    for t in (.08, .18, .28, .38, .48):
        part = x[round(SR*t):round(SR*(t+.24))]
        p = abs(np.fft.rfft(part*np.hanning(len(part)), 65536))**2
        scores = np.sqrt(np.interp(np.arange(1, 11)[:, None]*grid, hz, p)).sum(0)
        index = int(np.argmax(scores))
        ratio = hz/grid[index]
        harmonic = (ratio > .5) & (abs(ratio-np.rint(ratio)) < .23)
        if 0 < index < len(grid)-1 and p[harmonic].sum() > .5*p.sum():
            estimates.append(grid[index])
    return float(np.median(estimates)) if len(estimates) >= 3 else None


def render(case, variant, frequency, seed, *, profile=(), strike_model='fixed'):
    mode = case['mode']
    params = {'string': case['string']}
    if variant == 'legacy':
        # The old source has no dedicated thumb/pop. Give them a harder
        # pluck and stronger clank than its ordinary picked control.
        slap = mode in ('thumb', 'pop')
        bass = BassGuitar(brightness=.8 if slap or mode == 'pick' else .4, clank=1. if slap else .3)
        params['palm_mute'] = mode == 'mute'
    elif variant in ('common', 'articulated', 'neck_strike', 'round', 'studio'):
        bass = (BassGuitar.studio(bass_profile=profile, strike_model=strike_model)
                if variant == 'studio' else BassGuitar.articulated())
        params['technique'] = 'finger' if variant == 'common' else mode
        if variant == 'neck_strike' and mode == 'thumb':
            params['pick_position'] = bass.pick_position*2.98
        if variant == 'round':
            bass = BassGuitar.articulated(tone=.05)
    else:
        raise ValueError('unknown source')
    v = Voice(frequency, case['pitch'], 1.6, .7, params)
    y = bass.voice(v, CTX, np.random.default_rng(seed))
    for fx in bass.inserts():
        y = fx.process(y[None], CTX)[0]
    return align(y)[0]


def db(x):
    return float(10*np.log10(1e-15+np.mean(x*x)))


def normalized(y):
    return y*10**((-24.-db(y[4410:13230]))/20.)


def signature(y, freq):
    """Impact contrasts, high-frequency power and sustained harmonic ratios."""
    y = normalized(y)
    shape = []
    for a, b in ((0., .02), (.02, .08), (.12, .38), (.75, 1.35)):
        frame = y[round(a*SR):round(b*SR)]
        shape.append(max(-60., db(frame)+24.))
        if a < .75:
            f, p = welch(frame, SR, nperseg=min(2048, len(frame)))
            for edge in (500, 2000):
                shape.append(float(10*np.log10(max(1e-6, p[f > edge].sum()/max(p.sum(), 1e-20)))))
    frame = y[4410:17640]
    p = abs(np.fft.rfft(frame*np.hanning(len(frame)), 65536))**2
    hz = np.fft.rfftfreq(65536, 1/SR)
    powers = np.array([p[abs(hz-k*freq) < freq*.24].sum() for k in range(1, 11)])
    shape.extend(10*np.log10(np.maximum(1e-5, powers/max(powers.sum(), 1e-20))))
    return np.array(shape)


def features(x, freq, ear):
    y = normalized(x)
    signature_db = signature(y, freq)
    parts = {}
    for key, (a, b) in WINDOWS.items():
        w = y[round(a*SR):round(b*SR)]
        parts[key] = [abs(stft(w, SR, nperseg=n)[2]) for n in (512, 2048)], db(w)
    return signature_db, parts, ear.embed_audio(y, SR) if ear else None


def pairs(rows):
    groups = {}
    for row in rows:
        if 'rejected' not in row:
            key = row['bass'], row['string'], row['fret']
            group = groups.setdefault(key, {})
            if row['mode'] in group:
                raise ValueError('duplicate technique on the same bass, string and fret')
            group[row['mode']] = row
    for (bass, string, fret), group in groups.items():
        for left, right in combinations(STYLES, 2):
            if left not in group or right not in group:
                continue
            a, b = group[left], group[right]
            ref = np.subtract(a['signature'], b['signature'])
            row = dict(bass=bass, string=string, fret=fret, pair=f'{left}-{right}')
            for name in VARIANTS:
                delta = np.subtract(a[name]['equal_pitch'], b[name]['equal_pitch'])
                # Positive iff the correct assignment has lower total
                # squared distance to the recordings than the swapped one.
                row[name] = dict(dot=float(ref@delta), error=float(abs(ref-delta).mean()))
            yield row


def locate(case, *, retry_onset=False):
    """Keep the original alignment unless it fails the known-pitch test.

    On failure only, a stronger threshold can bypass a quiet preceding
    noise. The later candidate must still meet the same pitch criterion.
    No synthetic audio or comparison score is involved in this choice.
    """
    prior = 440.*2**((case['pitch']-69)/12)
    x, start = read(case)
    hz = tuning(x, prior) if len(x) == SPAN else None
    if retry_onset and hz is None and len(x) == SPAN:
        candidate, later = read(case, threshold=.30)
        if later > start and len(candidate) == SPAN:
            found = tuning(candidate, prior)
            if found is not None:
                return candidate, later, found, start
    return x, start, hz, None


def impact(y, frequency):
    """Early and late levels, ten harmonics, and time of the high-frequency peak."""
    y = normalized(y)
    high = sosfilt(butter(3, (2750., 8000.), fs=SR, btype='bandpass', output='sos'), y[:round(.082*SR)])
    window = np.ones(round(.003*SR))
    peak_ms = float(np.argmax(np.convolve(high**2, window, mode='same')[:round(.07*SR)])*1000./SR)
    return signature(y, frequency), peak_ms


def fit_profiles(cases, seed=919, *, retry_onset=False, steps=2):
    """Estimate per-instrument medians across positions, independent of note order."""
    if steps<1:
        raise ValueError('at least one fit step is required')
    banks={}
    seen=set()
    rejected=[]
    for case in cases:
        key=case['bass'],case['string'],case['fret'],case['mode']
        if key in seen or case['sha256'] in seen:
            raise ValueError('duplicate reference or position')
        seen.update((key,case['sha256']))
        x,_,hz,_=locate(case,retry_onset=retry_onset)
        if hz is None:
            rejected.append(case['member'])
            continue
        banks.setdefault(str(case['bass']),[]).append((case,signature(x,hz)))
    if not banks:
        raise ValueError('no usable references')
    result={'seed':seed,'steps':steps,'rejected':rejected,'profiles':{},
            'sources':[case['sha256'] for case in cases], 'styles':list(STYLES)}
    for label,entries in banks.items():
        rows=np.zeros((len(STYLES),SIZE))
        for step in range(steps):
            for i,mode in enumerate(STYLES):
                diffs=[]
                for case,target in entries:
                    if case['mode']!=mode:
                        continue
                    freq=440.*2**((case['pitch']-69)/12)
                    noise=seed+25*case['string']+case['fret']
                    y=render(case,'studio',freq,noise,profile=rows.tolist())
                    diffs.append(target-signature(y,freq))
                if not diffs:
                    continue
                if len(diffs)<3:
                    raise ValueError('provide at least three positions per observed technique')
                delta=np.median(diffs,axis=0)
                # Reduce double correction between harmonic and broadband controls.
                # A floored partial on both sides supplies a zero update.
                move=np.r_[.60*delta[10:], .41*(delta[1:3]+delta[4:6]),
                           .56*delta[7:9], .71*delta[0],.78*delta[3],.86*delta[9]]
                rows[i]=np.clip(rows[i]+move,-np.asarray(LIMITS),LIMITS)
            print(label,step+1,len(entries),flush=True)
        result['profiles'][label]=rows.round(4).tolist()
    return result


def compare_studio(cases, seed=919, *, retry_onset=False, profiles=None):
    """Identify isolated gestures given the fret and string, without the label.

    The competing takes share nominal pitch, velocity and random seed. Cache
    only analysis vectors. Each distinct key has exactly five candidates per
    instrument, independent of manifest order or which recordings were present.
    """
    cache = {}
    if profiles is not None:
        if profiles['styles'] != list(STYLES):
            raise ValueError('unexpected gesture order')
        if set(profiles['sources']).intersection(case['sha256'] for case in cases):
            raise ValueError('calibration recording reused in the audit')
    seen = set()
    rows = []
    for case in cases:
        row = {k: case[k] for k in ('mode', 'string', 'fret', 'pitch', 'bass', 'split')}
        if case['sha256'] in seen:
            raise ValueError('duplicate reference')
        seen.add(case['sha256'])
        rows.append(row)
        x, start, hz, earlier = locate(case, retry_onset=retry_onset)
        row.update(onset=start/SR, hz=hz, retried=earlier is not None)
        if hz is None:
            row['rejected'] = 'short window' if len(x) != SPAN else 'pitch unsupported'
            continue
        target, peak = impact(x, hz)
        row.update(signature=target.tolist(), peak_ms=peak)
        key = case['string'], case['fret']
        prior = 440.*2**((case['pitch']-69)/12)
        variants = {'articulated': (), 'studio': ()}
        if profiles is not None:
            variants['matched'] = validate_profile(profiles['profiles'][str(case['bass'])])
        for name, profile in variants.items():
            if (key, name, profile) not in cache:
                noise = seed + 25*key[0] + key[1]
                source = 'studio' if name == 'matched' else name
                cache[key, name, profile] = {
                    mode: impact(render(dict(case, mode=mode), source, prior, noise, profile=profile), prior)
                    for mode in STYLES
                }
            bank = cache[key, name, profile]
            distances = {mode: float(abs(target-vector).mean()) for mode, (vector, _) in bank.items()}
            predicted = min(distances, key=distances.get)
            vector, timing = bank[case['mode']]
            delta = vector-target
            row[name] = dict(predicted=predicted, distances_db=distances, delta_db=delta.tolist(),
                             peak_delta_ms=timing-peak, attack_db=float(abs(delta[:6]).mean()),
                             harmonics_db=float(abs(delta[10:]).mean()), tail_db=float(abs(delta[9])),
                             error_db=float(abs(delta).mean()))
        if len(rows) % 50 == 0:
            print(len(rows), case['member'], flush=True)
    return dict(seed=seed, notes=rows)


def audit(cases, output, ear=None, *, seed=271, controls=False, retry_onset=False):
    rows, seen = [], set()
    for case in cases:
        row = {k: case[k] for k in ('mode', 'string', 'fret', 'pitch', 'bass', 'split')}
        if case['sha256'] in seen:
            raise ValueError('duplicate reference')
        seen.add(case['sha256'])
        rows.append(row)
        x, start, hz, rejected_start = locate(case, retry_onset=retry_onset)
        if rejected_start is not None:
            row['earlier_onset'] = rejected_start/SR
        prior = 440.*2**((case['pitch']-69)/12)
        row.update(onset=start/SR, hz=hz)
        if hz is None:
            row['rejected'] = 'short window' if len(x) != SPAN else 'pitch unsupported'
            print(case['member'], row['rejected'], flush=True)
            continue
        target, spectra, reference = features(x, hz, ear)
        row['signature'] = target.tolist()
        variants = list(VARIANTS)
        if controls and case['mode'] == 'thumb':
            variants.append('neck_strike')
        if controls and case['bass'] == 2:
            variants.append('round')
        for name in variants:
            y = render(case, name, hz, seed)
            h, parts, vector = features(y, hz, ear if name != 'common' else None)
            equal = render(case, name, prior, seed)
            result = dict(attack_db=float(abs(target[:6]-h[:6]).mean()),
                          shape_db=float(abs(target[10:]-h[10:]).mean()),
                          equal_pitch=signature(equal, prior).tolist(),
                          mert=float(reference@vector) if vector is not None else None)
            for key, (z, rms) in parts.items():
                target_z, level = spectra[key]
                sc = [np.linalg.norm(a-b)/max(1e-16, np.linalg.norm(b)) for a, b in zip(z, target_z, strict=True)]
                result[key] = dict(sc=float(np.mean(sc)), db=float(rms-level))
            row[name] = result
        if len(rows) % 10 == 0:
            print(len(rows), case['member'], flush=True)
    results = dict(seed=seed, notes=rows, pairs=list(pairs(rows)))
    output.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=271)
    parser.add_argument('--compare-studio', action='store_true',
                        help='compare studio and articulated at nominal pitch and infer playing technique')
    parser.add_argument('--fit-studio', action='store_true', help='estimate one bass profile per instrument')
    parser.add_argument('--profiles', type=Path, help='include fitted profiles in the studio audit')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--controls', action='store_true', help='also test a neck-side slap and a darker Warwick DI')
    parser.add_argument('--retry-onset', action='store_true', help='retry at 30%% only after a failed pitch check')
    args = parser.parse_args()
    if args.profiles and not args.compare_studio:
        parser.error('--profiles requires --compare-studio')
    if args.fit_studio and args.compare_studio:
        parser.error('use disjoint calibration and evaluation manifests')
    if args.compare_studio or args.fit_studio:
        if args.checkpoint or args.controls:
            parser.error('the studio audit uses nominal pitch without checkpoint or controls')
        cases = json.loads(args.manifest.read_text())
        if args.fit_studio:
            result = fit_profiles(cases, args.seed, retry_onset=args.retry_onset)
        else:
            profiles = json.loads(args.profiles.read_text()) if args.profiles else None
            result = compare_studio(cases, args.seed, retry_onset=args.retry_onset, profiles=profiles)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        raise SystemExit
    ear = None
    if args.checkpoint:
        import torch

        torch.set_num_threads(2)
        ear = MertEar(args.checkpoint)
    audit(json.loads(args.manifest.read_text()), args.output, ear, seed=args.seed, controls=args.controls,
          retry_onset=args.retry_onset)
