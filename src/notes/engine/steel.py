"""Broadband radiation and two-stage losses for a picked steel string."""
from __future__ import annotations

import numpy as np

# Interpolate on log frequency / log mode number, never on a MIDI key.
BRIDGE = (80, 95, 105, 120, 144, 165, 190, 210, 235, 260, 300, 360, 440,
          550, 690, 850, 1050, 1300, 1600, 2100, 2700, 3400, 4400, 5600, 7200, 9300)
ORDER = (1, 2, 3, 4, 6, 8, 12, 18, 28)
STIFFNESS = np.array([14, 39, 24, 26, 44, 107])*1e-6
TOUCH = (.35, .63, .90)


def _spline(x, knots):
    log = np.log2(knots)
    k = np.interp(np.log2(x), log, np.arange(len(log)))
    return np.maximum(0., 1.-np.abs(k[..., None]-np.arange(len(knots))))


def basis(index, fret, f0, h, velocity):
    """Design matrices for modal pressure (dB), slow loss (dB/s) and early loss (dB)."""
    hz = f0*h
    pos = (fret-8.)/12.
    string = np.eye(6)[index]
    soft = np.clip((TOUCH[1]-velocity)/(TOUCH[1]-TOUCH[0]), 0., 1.)
    hard = np.clip((velocity-TOUCH[1])/(TOUCH[2]-TOUCH[1]), 0., 1.)
    shape = _spline(h, ORDER)
    low = np.minimum(np.log2(h), 3.)/3.
    high = np.minimum(hz/4000., 2.5)
    body = _spline(hz, BRIDGE)
    volume = np.column_stack((body, shape, soft[:, None]*shape, hard[:, None]*shape,
                              string, string*pos[:, None], string*low[:, None],
                              soft[:, None]*string, hard[:, None]*string, low*pos,
                              pos*soft, pos*hard, np.minimum(high, 1.)*soft, np.minimum(high, 1.)*hard))
    rate = np.column_stack((string, string*pos[:, None], string*low[:, None], high,
                            high*pos, np.maximum(0., np.log2(h)-2.), soft, hard))
    front = np.column_stack((string, low, high, pos, soft, hard))
    return volume, rate, front


# Robust pressure and loss fit on 225 isolated Meta Steel Guitar v1.0.1
# notes (CC0). See tools/steel_audit.py. No recordings or phase data.

PRESSURE = np.array([
    -9.8516, -4.8084, -6.9614, 6.0035, 2.3379, 4.9162, -0.9924, 5.6846, 1.8293,
    3.5701, 4.8559, -1.6674, -5.7514, -3.7337, -10.3599, -4.7828, -5.0742, -10.9332,
    -11.1043, -12.9596, -7.4795, -9.1845, -5.3448, -10.9470, -10.6270, -8.2508, -7.6939,
    -5.0801, -8.3644, -8.8943, -7.8092, -8.4925, -14.8497, -19.6004, -30.8320, 6.9406,
    -1.2044, -4.0828, -7.2003, -10.6748, -10.9812, -12.5727, -12.5139, -9.9101, -0.2339,
    0.8061, 2.2840, 2.3626, 3.3996, 3.7232, 4.7094, 5.0951, 3.7191, -18.5753,
    -19.9048, -20.5885, -17.2054, -18.5209, -16.8215, 4.9145, 4.3449, 5.7663, 3.1603,
    4.6530, 4.8720, -15.1260, -12.5897, -13.2490, -18.6770, -16.7629, -16.1408, -13.2343,
    -11.9477, -13.7161, -10.4754, -6.9485, -5.8776, 4.5004, 3.0534, 5.0436, 5.4479,
    4.5655, 3.2544, -8.5082, -7.6694, 1.2705, 13.9595, 2.3232,
])

RATE = np.array([
    14.6730, 9.6120, 8.9566, 7.0488, 8.4748, 9.5562, -0.7905, 3.1452, 0.5330,
    1.3285, 4.9592, 5.6044, -1.6518, 2.8804, 0.3928, 2.4629, 1.6701, 1.1005,
    5.0701, 18.4921, 7.6761, -0.4950, 1.4803,
])

FRONT = np.array([
    -2.4200, -0.1890, -0.5819, 2.1744, 2.1523, 3.0736, 2.3831, 5.8682, 4.1170,
    0.0416, 0.5981,
])
for _table in (STIFFNESS, PRESSURE, RATE, FRONT):
    _table.flags.writeable = False


def modes(index, fret, f0, velocity, sr, *, open_stiffness=()):
    """Stiff-string partials and pressure at 55 ms, slow and fast decay."""
    b = (open_stiffness[index] if open_stiffness else STIFFNESS[index])*2.**(fret/6.)
    h = np.arange(1., 81.)
    hz = h*f0*np.sqrt((1+b*h*h)/(1+b))
    keep = hz < min(.47*sr, 14500.)
    h, hz = h[keep], hz[keep]
    args = np.full(h.shape, index), np.full(h.shape, fret), f0, h
    x, y, z = basis(*args, np.full(h.shape, velocity))
    db = x@PRESSURE
    # A single take per dynamic sometimes reverses the order of the
    # fundamental. Constrain the continuous response relative to mf.
    medium = basis(*args, np.full(h.shape, TOUCH[1]))[0]@PRESSURE
    soft = np.clip((TOUCH[1]-velocity)/(TOUCH[1]-TOUCH[0]), 0., 1.)
    hard = np.clip((velocity-TOUCH[1])/(TOUCH[2]-TOUCH[1]), 0., 1.)
    if soft:
        db = np.minimum(db+1.5*soft, medium-1.6*soft)
    if hard:
        db = np.maximum(db-1.8*hard, medium+1.6*hard)
    db -= 12.*np.maximum(0., np.log2(h/28.))+21.*np.maximum(0., np.log2(hz/8700.))
    if velocity < TOUCH[0]:
        db += 20.*np.log10(max(1.e-6, velocity/TOUCH[0]))
    elif velocity > TOUCH[2]:
        db += 18.*(velocity-TOUCH[2])
    return h, hz, db, np.maximum(4., y@RATE), np.clip(z@FRONT, -3., 16.)
