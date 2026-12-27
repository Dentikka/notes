"""Fit scalar pluck geometry and decay laws on a calibration-only EGFxSet manifest.

Run from the notes workspace. Supply the manifest and output JSON path.
No waveforms or measured phases are exported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from notes.ears.note_profile import profile_note
from notes.engine.coil import OPEN, PICKUPS, mode_parameters
from pedal_audit import SR, audio
from scipy.optimize import least_squares

# Bridge, middle, neck, bridge slant, pluck, offset per string, fret dependence,
# hand spread, node floor, spectral tilt per string, tilt change, spatial damping,
# fundamental and higher-mode decay rates per string, powers of mode and fret,
# frequency losses, onset level and colour, onset time.
START = [.063, .154, .237, .003, .13, 0., .9, .022, .064, *([.85]*6), .25, 2.,
         *([6.]*6), *([1.5]*6), 1.15, .55, 1., 2., 2., .105]
LOW = [.038, .125, .205, -.005, .075, -.012, 0., .006, .012, *([.15]*6), -1., 0.,
       *([1.]*6), *([.1]*6), .6, -.65, 0., 0., 0., .025]
HIGH = [.085, .18, .27, .008, .22, .012, 1.3, .075, .35, *([1.85]*6), 1.3, 10.,
        *([18.]*6), *([6.]*6), 2., 2., 6., 12., 9., .45]
TIMES = np.array([.055, .16, .34, .61, 1., 1.6, 2.4])
H = np.arange(1., 25.)


def observe(case):
    x = audio(case['Clean'])
    nominal = 440.*2**((case['pitch']-69)/12.)
    obs = profile_note(x[:SR], SR, nominal, harmonics=8, partial_mode='tracked', analysis_window=.12)
    hz = obs.f0 if obs.frequency_supported else nominal
    freq = np.fft.rfftfreq(32768, 1/SR)
    ends = np.searchsorted(freq, np.array([hz*H-np.minimum(hz*.31, np.maximum(16., .008*hz*H)),
                                           hz*H+np.minimum(hz*.4, np.maximum(16., .018*hz*H))]))
    values = []
    for t in TIMES:
        n = int(.095*SR) if t < .1 else int(.18*SR)
        start = round(t*SR)-n//2
        w = np.hanning(n)
        spec = abs(np.fft.rfft(x[start:start+n]*w, n=32768)/w.sum())**2
        values.append([spec[a:b].max() if b > a else 0. for a, b in ends.T])
    return hz, 10*np.log10(1e-14+np.array(values))


def relative(level):
    return level-10*np.log10(np.sum(10**(level[:, 2:3]/10.), axis=2, keepdims=True))


def fit(cases):
    hashes = [c['Clean']['sha256'] for c in cases]
    if not cases or len(set(hashes)) != len(cases) or any(c['role'] != 'calibration' for c in cases):
        raise ValueError('unique calibration notes required')
    if any(c['pitch'] != OPEN[c['string']-1]+c['fret'] for c in cases):
        raise ValueError('inconsistent string and fret')
    notes = [observe(c) for c in cases]
    hz = np.array([f for f, _ in notes])[:, None]
    target = relative(np.stack([v for _, v in notes]))
    string = np.array([c['string']-1 for c in cases])[:, None]
    coil = np.array([PICKUPS.index(c['pickup'].lower()) for c in cases])[:, None]
    ratio = 2.**(np.array([c['fret'] for c in cases])[:, None]/12.)
    freq = hz*H
    # Nominal two-pole pickup filter. Small-signal levels in dB.
    corner = np.array([4000., 3600., 3000.])[coil]
    w = np.tan(np.pi*freq/SR)/np.tan(np.pi*corner/SR)
    response = -10.*np.log10((1.-w*w)**2+(w/.7)**2)
    t = TIMES[:, None]
    # Avoid fitting the stationary noise floor on quiet partials.
    floor = -52.
    active = (freq[:, None] < 6500.) & (target > floor-12.)
    weights = (.4+np.clip((target+48.)/36., 0., 1.))[active]

    def error(p):
        db, loss, lift, tau = mode_parameters(p, string, coil, ratio, H, hz)
        pred = relative((db+response)[:, None]-loss[:, None]*t+lift*np.exp(-t/tau))
        return weights*(np.maximum(floor, pred[active])-np.maximum(floor, target[active]))

    sol = least_squares(error, START, bounds=(LOW, HIGH), loss='soft_l1', f_scale=3.,
                        x_scale='jac', max_nfev=64, ftol=2e-6)
    return dict(dry_hashes=hashes, parameters=sol.x.tolist(), evaluations=sol.nfev, converged=bool(sol.success),
                weighted_mae=[float(np.mean(abs(error(np.array(v))))) for v in (START, sol.x)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = fit(json.loads(args.manifest.read_text()))
    print(result['converged'], result['evaluations'], result['weighted_mae'])
    print(np.round(result['parameters'], 6))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
