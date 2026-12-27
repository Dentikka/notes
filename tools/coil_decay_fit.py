"""Estimate a pitch- and touch-dependent decay law from isolated DI notes.

Inputs are a disjoint calibration manifest and an output path. Work on
band energies and note levels. No measured audio, phases or per-note
spectra are used at synthesis time.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
from notes.engine.coil import OPEN, PICKUPS, STIFFNESS, mode_parameters
from notes.engine.coil_response import CoilResponse
from notes.engine.instruments.single_coil import _PARAMS
from pedal_audit import SR, audio
from scipy.optimize import least_squares
from scipy.signal import welch

STARTS = (.14, .74, 1.44, 2.24)
BANDS = (50., 450., 1250., 2500., 6000.)
KEYS = [field.name for field in fields(CoilResponse) if field.name != 'secondary_corner']


def band_levels(x):
    """Hann power relative to the first window, no time or pitch warping."""
    freq, p = welch(np.stack([x[round(t*SR):round(t*SR)+19200] for t in STARTS]),
                    SR, nperseg=19200)
    bands = np.add.reduceat(p, np.searchsorted(freq, BANDS), axis=-1)[..., :-1]
    return np.column_stack((p.sum(-1), bands))/p[0].sum()


def geometry(cases):
    """Precompute the analytic magnitudes, filter and mode decay times."""
    idx = np.array([c['string']-1 for c in cases])[:, None]
    coil = np.array([PICKUPS.index(c['pickup'].lower()) for c in cases])[:, None]
    hz = 440.*2.**((np.array([c['pitch'] for c in cases])[:, None]-69)/12.)
    ratio = 2.**(np.array([c['fret'] for c in cases])[:, None]/12.)
    vel = np.array([c['velocity'] for c in cases])[:, None]
    h = np.arange(1., 41.)
    b = np.array(STIFFNESS)[idx]*ratio**2
    freq = hz*h*np.sqrt((1.+b*h*h)/(1.+b))
    db, loss, lift, tau = mode_parameters(_PARAMS, idx, coil, ratio, h, hz)
    db += 5.5*.32*(vel-.75)*np.log2(h)
    w = np.tan(np.pi*np.minimum(freq, 12500.)/SR)/np.tan(np.pi*np.array([4000., 3600., 3000.])[coil]/SR)
    response = (freq < 12500.)/((1.-w*w)**2+(w/.7)**2)
    bands = np.stack([np.ones_like(hz*h), *[((freq >= left) & (freq < right)).astype(float)
                                           for left, right in zip(BANDS[:-1], BANDS[1:], strict=True)]], axis=-1)
    t = np.array(STARTS)[:, None]+.2
    fret = np.minimum(14., 12.*np.log2(ratio))
    rate = .5*(-1.+2.54*(idx >= 3)+.773*(fret-5.))
    u = np.maximum(0., t-.8)
    ramp = np.minimum(.2, u)
    decay = loss[:, None]*t+rate[:, None]*(u-ramp+2.5*ramp*ramp)
    attack = lift*np.exp(-t/tau)

    def predict(profile):
        gain, primary, secondary = profile.factors(hz, ratio, vel, h, freq)
        base = response[:, None]*10.**(((db+gain)[:, None]+attack)/10.)
        power = base*(10.**(-decay/(10.*primary[:, None]))+.19**2*10.**(-decay/(10.*secondary[:, None])))
        summed = power@bands
        return summed/summed[:, :1, :1]

    return predict


def fit(cases):
    if (not cases or any(c['role'] != 'calibration' for c in cases)
            or len({c['Clean']['sha256'] for c in cases}) != len(cases)):
        raise ValueError('unique calibration notes required')
    if any(c['pitch'] != OPEN[c['string']-1]+c['fret'] for c in cases):
        raise ValueError('inconsistent string and fret')
    observed = np.stack([band_levels(audio(c['Clean'])) for c in cases])
    predict = geometry(cases)
    low = [.55, -.65, -.8, -1.5, -.8, 1., -4., -8.]
    high = [2.4, .65, .8, 1.5, .8, 3.8, 4., 8.]
    start = [1., 0., 0., 0., 0., 1.65, 0., 0.]
    weights = np.array([2.4, .72, .8, .72, .65])
    strength = .4+.6*np.clip((10*np.log10(1e-14+observed)+55.)/34., 0., 1.)

    def db(power):
        return 10.*np.log10(power+10**(-55./10.))

    def run(active):
        def profile(x):
            return CoilResponse(**{KEYS[i]: v for i, v in zip(active, x, strict=True)})

        def residual(x):
            pred = predict(profile(x))
            prior = (x-np.array([1., 0., 0., 0., 0., 1., 0., 0.])[active])
            ridge = prior*np.array([3., 6., 6., 4., 6., 1., 1., .8])[active]
            return np.r_[((db(pred)-db(observed))*weights*strength).ravel(), ridge]

        opt = least_squares(residual, np.array(start)[active], loss='soft_l1', f_scale=3., max_nfev=64,
                            bounds=(np.array(low)[active], np.array(high)[active]), x_scale='jac')
        result = profile(opt.x)
        return dict(response=asdict(result), cost=float(opt.cost), success=bool(opt.success))

    fixed = [0, 1, 2, 4, 6]
    active = fixed if len({c['velocity'] for c in cases}) == 1 else [*fixed, 3, 7]
    return dict(sustain=run([0]), shared=run(active), split=run([*active, 5]),
                calibration=[c['Clean']['sha256'] for c in cases])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    fit_result = fit(json.loads(args.manifest.read_text()))
    for name in ('sustain', 'shared', 'split'):
        print(name, fit_result[name]['success'], round(fit_result[name]['cost'], 2),
              np.round(list(fit_result[name]['response'].values()), 4))
    args.output.write_text(json.dumps(fit_result, indent=2, allow_nan=False)+'\n')
