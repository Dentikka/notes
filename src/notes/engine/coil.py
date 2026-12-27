"""Effective string and magnetic pickup geometry for isolated electric notes."""
from __future__ import annotations

import numpy as np

PICKUPS = ('bridge', 'middle', 'neck')
OPEN = (64, 59, 55, 50, 45, 40)
# Effective B at the open length, in string order (high e to low E).
STIFFNESS = (18e-6, 25e-6, 104e-6, 49e-6, 103e-6, 140e-6)


def mode_parameters(coef, index, coil, ratio, h, hz, *, pick=None, position=None):
    """Amplitude (dB), sustained loss (dB/s), transient excess (dB) and duration (s).

    Index and coil are zero based. The shortening ratio is open length
    divided by vibrating length. All inputs can be broadcast for fitting.
    The pickup resonance itself is applied downstream of the string sum.
    """
    magnet = coef[:3][coil]+coef[3]*(index-2.5)*(coil == 0) if position is None else position
    contact = coef[4]+coef[5]*(index-2.5) if pick is None else pick
    # The pickup is fixed. The hand can follow a fraction of the fret shift.
    u = np.minimum(.965, magnet*ratio)
    v = np.minimum(.92, contact*ratio**coef[6])
    pickup = np.sin(np.pi*h*u)
    pluck = np.sin(np.pi*h*v)
    # Finite suppression at the nodes. Average power over a range of pick
    # locations, with a Gaussian spread around the nominal release point.
    weight = np.exp(-2.*(np.pi*h*coef[7]*ratio**coef[6])**2)
    power = (pickup**2+coef[8]**2)*(weight*pluck**2+.5*(1.-weight))
    tilt = coef[9:15][index]+coef[15]*(ratio-1.)
    level = 10.*np.log10(power)-20.*tilt*np.log10(h)-coef[16]*(h*ratio/12.)**2
    loss = coef[17:23][index]+coef[23:29][index]*(h-1.)**coef[29]*ratio**coef[30]
    loss += coef[31]*(h*hz/1000.)**1.5
    lift = coef[32]+coef[33]*np.log2(h)
    return level, loss, lift, coef[34]
