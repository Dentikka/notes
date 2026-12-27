"""Calibrate and audit a guitar combo and a flat-wound DI voicing.

Reference: H. Pedroza et al., Guitar-TECHS, P1_chords.zip (CC BY 4.0)
https://zenodo.org/records/14963133 . Four groups of major triads for
calibration, diminished and augmented for development, minor and seventh
chords held out together by entire take. No reference sound is exported.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from notes import Cabinet, CoilResponse, PedalDrive, SingleCoilGuitar
from notes.engine import RenderContext, Voice
from notes.engine.dsp import biquad, filt
from notes.performance import read_midi_performance
from scipy.io import wavfile
from scipy.signal import correlate

SR = 48000
CTX = RenderContext(sr=SR, bpm=60.)
DIGEST = 'be9ef8bbdceb1912d565254e607a6d94'
# Type, centre, Q, gain. Biquads are synthesized at the requested rate.
KNOTS = (95., 117., 169., 240., 360., 500., 780., 990., 1200., 1540., 1880.,
         2290., 2730., 3320., 3700., 4110., 5080.)

def catalog(archive, folder):
    (folder/'midi').mkdir(parents=True, exist_ok=True)
    for path in sorted(archive.namelist()):
        if not (path.startswith('P1_chords/midi/midi_') and path.endswith('.mid')):
            continue
        name = Path(path).stem[5:]
        if name == 'Drop3_m7b5':
            continue  # Unmatched key-on in this particular release.
        quality = name.split('_')[1]
        split = 'fit' if quality == 'maj' else 'development' if quality in ('dim', 'aug') else 'test'
        (folder/'midi'/Path(path).name).write_bytes(archive.read(path))
        yield name, split


def pair(archive, name):
    out = []
    for source in ('directinput', 'micamp'):
        path = f'P1_chords/audio/{source}/{source}_{name}.wav'
        sr, x = wavfile.read(io.BytesIO(archive.read(path)))
        assert sr == SR and x.ndim == 1 and x.dtype.kind == 'i'
        out.append(x.astype(float)/2**(x.itemsize*8-1))
    return out


def delay(x, y):
    # Find the broad cross-channel delay from an onset. Bound at 100 ms.
    a = np.diff(x)
    b = np.diff(y)
    r = correlate(b, a, mode='full', method='fft')
    mid = len(a)-1
    region = abs(r[mid-SR//10:mid+SR//10+1])
    lag = int(region.argmax()-SR//10)
    return lag, region.max()/np.sqrt((a@a)*(b@b))


def db(x):
    return 20.*np.log10(np.maximum(1.e-12, abs(x)))


def spectra(x, y, lag):
    n = 8192
    segs = np.arange(0, int(1.7*SR)-n, 4096)[:, None]+np.arange(n)
    start = int(.1*SR)
    a = np.fft.rfft(x[start+segs]*np.hanning(n))
    b = np.fft.rfft(y[start+lag+segs]*np.hanning(n))
    return np.stack([(abs(a)**2).sum(0), (abs(b)**2).sum(0),
                     (a.conj()*b).sum(0)])


def clean(stats):
    # Reject strong broadband discontinuities on calibration chords only.
    f = np.fft.rfftfreq(8192, 1/SR)
    a = stats[:, :2, :].real
    top = .5*db(a[:, :, f > 9000].sum(-1)/a[:, :, f < 5000].sum(-1))
    return (top[:, 0] < -52.) & (top[:, 1] < -46.)


def fit_response(stats):
    """Fit bounded analytic filters. Discard phase and low-coherence bins."""
    from scipy.optimize import least_squares

    f = np.fft.rfftfreq(8192, 1/SR)
    curves = []
    for group in stats:
        good = clean(group)
        a, b, ab = group[good].sum(0)
        coh = (abs(ab)**2/(a*b)).real
        gain = db(ab/a)
        curves.append((coh, gain))
    c, y = np.array(curves).transpose(1, 0, 2)
    valid = (c > .60) & (f > 78.) & (f < 7150.)
    # Use one robust center per frequency, giving players' string
    # groups similar weight, and emphasize equal log-frequency spans.
    select = valid.sum(0) >= 1
    x = f[select]
    target = np.nanmedian(np.where(valid[:, select], y[:, select], np.nan), axis=0)
    weights = np.sqrt(np.mean(c[:, select], axis=0)/(x/500.))
    z = np.exp(-2j*np.pi*x/SR)
    z2 = z*z
    initial = np.array([[f0, 2. if f0<2000 else 4., 0.] for f0 in KNOTS])
    low = np.array([[f0*.88, .6, -13.] for f0 in KNOTS])
    high = np.array([[f0*1.12, 12., 13.] for f0 in KNOTS])
    def error(p):
        shift, bass, cut = p[:3]
        pars = p[3:].reshape(-1, 3)
        freqs, q, gain = pars.T
        w = (2*np.pi/SR)*freqs
        a = np.sin(w)/(2*q)
        amp = 10.**(gain/40.)
        mid = (1.+z2)-2.*np.cos(w[:, None])*z
        u = a[:, None]*(1.-z2)
        response = db((mid+u*amp[:, None])/(mid+u/amp[:, None])).sum(0)+shift
        for kind, freq, q0 in [('highpass', bass, .75), ('lowpass', cut, .51764),
                               ('lowpass', cut, .70711), ('lowpass', cut, 1.93185)]:
            b, a = biquad(kind, freq, SR, q0)
            response += db((b[0]+b[1]*z+b[2]*z2)/(1.+a[1]*z+a[2]*z2))
        return np.r_[(response-target)*weights, .15*gain, .11*q, (freqs/np.array(KNOTS)-1.)*7., (cut-5200.)/350.]
    result = least_squares(error, np.r_[0., 105., 5100., initial.ravel()],
                           bounds=(np.r_[-10., 75., 3950., low.ravel()], np.r_[10., 160., 5550., high.ravel()]),
                           loss='soft_l1', f_scale=1.5, max_nfev=130)
    return result.x


def fingering(notes, slot, name):
    """Use a stable event per requested string. Ignore brief MIDI mistriggers."""
    group, quality = name.split('_')
    count = 3 if quality in ('maj', 'min', 'dim', 'aug') else 4
    first = int(group[-1])-1
    strings = (1, 2, 3, 5) if group == 'Drop3' else tuple(range(first, first+count))
    entries = [r for r in notes if abs(r.onset-4*slot) < .42 and r.offset-r.onset >= .7]
    if sorted(r.channel for r in entries) != sorted(strings):
        return None
    if any(not 0 <= r.pitch-(64, 59, 55, 50, 45, 40)[r.channel] <= 20 for r in entries):
        return None
    if len(set(r.pitch for r in entries)) < count:
        return None
    if max(r.onset for r in entries)-min(r.onset for r in entries) > .27:
        return None
    return sorted(entries, key=lambda a: a.onset)


def slots(notes):
    return sorted({round(r.onset/4) for r in notes if r.offset-r.onset >= .7 and abs(r.onset-4*round(r.onset/4))<.42})


def grouped(notes, name, stride=2):
    entries = [(k, fingering(notes, k, name)) for k in slots(notes)]
    return [(k, group) for k, group in entries if group][::stride]


def plucks(model, events, start, duration=.85, seed=719):
    n = round(duration*SR)
    result = np.zeros((6, n))
    for j, r in enumerate(events):
        t = round((r.onset-start)*SR)
        hz = 440.*2**((r.pitch-69)/12)
        v = Voice(hz, r.pitch, duration, .75, {'string': r.channel+1})
        x = model.voice(v, CTX, np.random.default_rng(seed+100*r.pitch+j))
        result[r.channel, t:] += x[:n-t]
    for fx in model.inserts():
        result = fx.process(result, CTX)
    return result


def energies(x):
    out = []
    for lo, hi in ((0., .20), (.22, .45), (.5, .82)):
        a = x[..., round(lo*SR):round(hi*SR)]
        n = 4096
        blocks = np.lib.stride_tricks.sliding_window_view(a, n, axis=-1)[..., ::n//2, :]
        p = (abs(np.fft.rfft(blocks*np.hanning(n)))**2).mean(-2)
        out.append(p[..., :684])
    return np.stack(out, axis=-2)


def carrier():
    return SingleCoilGuitar(amplified=False, fret_damping=1., response=CoilResponse.preset('egfx'))


def training(archive, folder):
    real, strings = [], []
    for i in [1, 2, 3, 4]:
        name = f'Set{i}_maj'
        notes = read_midi_performance(folder/'midi'/f'midi_{name}.mid').notes
        x, _ = pair(archive, name)
        for _, events in grouped(notes, name):
            start = max(0., events[0].onset-.008)
            lo = round(start*SR)
            result = plucks(carrier(), events, start)
            strings.append(energies(result))
            real.append(energies(x[lo:lo+SR]))
        print('calibration', name, len(real), flush=True)
    return np.array(real), np.array(strings)


def load_fit(real, strings, split=True):
    """Fit the bridge response to powers. Keep attack, ring and aggregate level."""
    from scipy.optimize import least_squares

    f = np.fft.rfftfreq(4096, 1/SR)[:684]
    bins = np.searchsorted(f, np.geomspace(80., 8000., 21))
    z = np.exp(-2j*np.pi*f/SR)
    z2 = z*z
    flat = strings.transpose(0, 2, 1, 3).reshape(-1, 6, len(f))
    weights = np.array([1., .94, .72])

    def features(power):
        b = np.add.reduceat(power, bins, axis=-1)[..., :-1]
        total = b.sum(-1, keepdims=True)
        shape = np.maximum(-50., .5*db(b/total))
        edge = np.maximum(-58., .5*db(power[..., (f>=2500.) & (f<6000.)].sum(-1, keepdims=True)/total))
        return np.concatenate([shape, 1.65*edge, .8*db(total)], axis=-1)

    target = features(real)

    def transfer(kind, hz, q, gain=0.):
        b, a = biquad(kind, hz, SR, q, gain)
        return abs((b[0]+b[1]*z+b[2]*z2)/(1.+a[1]*z+a[2]*z2))**2

    def error(p):
        filt = np.array([transfer('lowpass', cut, p[-1])*10.**(gain/10.)
                         for cut, gain in zip(p[:count], p[count:2*count], strict=True)])
        if split:
            filt *= transfer('peak', p[-4], p[-3], p[-2])
        else:
            filt = np.repeat(filt, 6, axis=0)
        power = np.einsum('mhf,hf->mf', flat, filt).reshape(real.shape)
        diff = (features(power)-target)*weights[None, :, None]
        if split:
            return np.r_[diff.ravel(), np.diff(p[:6])/150., np.diff(p[6:12])*2.]
        return diff.ravel()

    count = 6 if split else 1
    low = [500.]*count+[-29.]*count+([2400., .45, -15.] if split else [])+[.48]
    high = [3500.]*count+[-8.]*count+([4200., 4., 0.] if split else [])+[1.25]
    init = [1350.]*count+[-17.]*count+([3300., 1., -4.] if split else [])+[.72]
    return least_squares(error, init, bounds=(low, high), loss='soft_l1', f_scale=3., max_nfev=70).x


def features_at(sig, times):
    result = []
    for lo, hi in times:
        x = sig[round(lo*SR):round(hi*SR)]
        n = 4096
        blocks = np.lib.stride_tricks.sliding_window_view(x, n)[::n//2]
        p = (abs(np.fft.rfft(blocks*np.hanning(n)))**2).mean(0)
        f = np.fft.rfftfreq(n, 1/SR)
        bins = np.searchsorted(f, np.geomspace(80., 8000., 21))
        b = np.add.reduceat(p, bins)[:-1]
        total = b.sum()
        colour = np.maximum(-50., .5*db(b/total))
        edge = .5*db(p[(f>=2500.) & (f<6000.)].sum()/total)
        result.append(np.r_[colour, edge, .5*db(total)])
    return np.array(result)


def windows(sig):
    return features_at(sig, ((0., .35), (.35, 1.15), (1.2, 2.2)))


def early(sig):
    return features_at(sig, ((0., .20), (.22, .45), (.5, .82)))


def flutter(sig):
    """Relative 20–160 Hz fluctuations of the upper-band envelope in the ring."""
    from scipy.signal import butter, sosfilt

    high = sosfilt(butter(3, [2500., 6000.], fs=SR, btype='bandpass', output='sos'), sig)
    env = np.sqrt(np.mean(high[round(.2*SR):round(.8*SR)].reshape(-1, SR//1000)**2, axis=1))
    spec = abs(np.fft.rfft((env-env.mean())*np.hanning(len(env))))**2
    hz = np.fft.rfftfreq(len(env), .001)
    return float(.5*db(spec[(hz >= 20.) & (hz <= 160.)].sum()/max(1e-14, (env.mean()*len(env))**2)))


def losses(reference, candidate):
    delta = candidate-reference
    return np.column_stack((abs(delta[:, :20]).mean(1), abs(delta[:, 20]), delta[:, 20],
                            abs(delta[:, 21]-delta[1, 21]), delta[:, 21]))


def lag_for(x, y, indices):
    estimates = [delay(x[k*4*SR:k*4*SR+24000], y[k*4*SR:k*4*SR+24000]) for k in indices]
    return int(np.median(np.array(estimates)[:, 0]))


def calibration(archive, folder):
    measurements = []
    for i in [1, 2, 3, 4]:
        x, y = pair(archive, f'Set{i}_maj')
        indices = [k for k in range(38) if k not in (12, 25)]
        lag = lag_for(x, y, indices)
        measurements.append([spectra(x[k*4*SR:], y[k*4*SR:], lag) for k in indices])
    spectra_by_set = np.array(measurements)
    print('retained for transfer:', [int(clean(g).sum()) for g in spectra_by_set], flush=True)
    filters = fit_response(spectra_by_set)
    real, strings = training(archive, folder)
    return dict(combo=filters.tolist(), common=load_fit(real, strings, False).tolist(),
                split=load_fit(real, strings).tolist())


def evaluate_voices(events, start, dry, mic):
    """Direct, mic, and controlled reamping. Identical pedals on both inputs."""
    combo = Cabinet(model='combo', room=0.)
    cab = Cabinet()
    drive = [PedalDrive.preset(stage) for stage in ('crunch', 'distortion')]

    def pedal(sig, effect):
        fixed = sig*(.035/np.sqrt(np.mean(sig[:round(SR*.82)]**2)))
        return combo.process(effect.process(fixed, CTX), CTX)

    def features(src, target=None):
        wet = combo.process(src, CTX) if target is None else target
        signals = [src, wet, *(pedal(src, fx) for fx in drive)]
        return [early(sig) for sig in signals], np.array([flutter(sig) for sig in signals])

    source = plucks(carrier(), events, start).sum(0)
    load = plucks(SingleCoilGuitar.flatwound(amplified=False), events, start).sum(0)
    common = filt(source, 'lowpass', 816.46748, SR, .56978)*10.**(-14.88694/20.)
    reference, modulation = features(dry, mic)
    out = {}
    for label, src in [('stock', source), ('common', common), ('flat', load)]:
        power, flutter_db = features(src)
        out[label+'_mod'] = abs(modulation-flutter_db).tolist()
        out[label] = [losses(v, early_src).tolist()
                      for v, early_src in zip(reference, power, strict=True)]
    out['stock_cab'] = losses(reference[1], early(cab.process(source, CTX))).tolist()
    out['flat_cab'] = losses(reference[1], early(cab.process(load, CTX))).tolist()
    return out


def evaluate(archive, folder, name, stride=4):
    x, y = pair(archive, name)
    notes = read_midi_performance(folder/'midi'/f'midi_{name}.mid').notes
    indices = slots(notes)
    lag = lag_for(x, y, indices)
    shift = max(0, -lag)
    models = dict(default=Cabinet(), dark=Cabinet(tone=0.), filtered=Cabinet(model='filters'),
                  combo=Cabinet(model='combo', room=0.))
    rig = []
    for k in indices:
        offset = 4*k*SR+shift
        a = x[offset:offset+round(2.3*SR)]
        b = y[offset+lag:offset+lag+len(a)]
        if len(a) < round(2.3*SR) or len(b) != len(a) or not np.any(a) or not np.any(b):
            raise ValueError(f'empty chord {name} {k}')
        target = windows(b)
        rig.append(dict(slot=k, **{key: losses(target, windows(fx.process(a, CTX))).tolist()
                                  for key, fx in models.items()}))
    voices = []
    eligible = grouped(notes, name, stride)
    for k, events in eligible:
        start = max(shift/SR, events[0].onset-.008)
        lo = round(start*SR)
        dry = x[lo:lo+round(.85*SR)]
        mic = y[lo+lag:lo+lag+len(dry)]
        _, score = delay(dry[:SR//2], mic[:SR//2])
        if score < .35:
            continue
        voices.append(dict(slot=k, confidence=float(score), **evaluate_voices(events, start, dry, mic)))
    return dict(name=name, lag=lag, rig=rig, voices=voices, selected=len(eligible))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('mode', choices=('fit', 'development', 'test'))
    args = parser.parse_args()
    folder = args.folder
    path = folder/'P1_chords.zip'
    with path.open('rb') as raw:
        if hashlib.file_digest(raw, 'md5').hexdigest() != DIGEST:
            raise ValueError('expected Guitar-TECHS P1_chords.zip')
    with zipfile.ZipFile(path) as archive:
        groups = list(catalog(archive, folder))
        if args.mode == 'fit':
            result = calibration(archive, folder)
        else:
            result = []
            for name, split in groups:
                if split == args.mode:
                    row = evaluate(archive, folder, name)
                    print(name, len(row['rig']), len(row['voices']), row['lag'], flush=True)
                    result.append(row)
    (folder/f'combo-{args.mode}.json').write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
