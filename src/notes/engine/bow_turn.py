"""Signed bow motion and residual string vibration during reversals."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def damp_turns(wave, sr, drive, amount):
    """Reduce treble as bow speed falls, preserving steady strokes and timing."""
    sos = butter(2, min(2400., .4*sr), fs=sr, btype="highpass", output="sos")
    high = sosfiltfilt(sos, wave, padlen=min(9, len(wave)-1))
    return wave - .5*amount*(1.-drive**2)*high


def speed_fraction(u, braking):
    """Speed from rest to steady motion, evaluated outward from the turn.

    The asymmetric curvature approximates normalized motion of the tip
    and frog relative to the cello (see tools/bow_turn_audit.py). Roll
    off the slope only at the join to the steady portion of the stroke.
    """
    u = np.clip(u, 0., 1.)
    speed = u+(.16 if braking else -.52)*u*(1.-u)
    tail = np.maximum(0., (speed-.80)*5.)
    return speed+.20*tail**2*(1.-tail)


def turn_curves(rows, t):
    """Return signed drive, residual quadrature amplitude and friction gain.

    A change of sign in the drive should not instantaneously erase the
    string's stored energy. Model the remaining vibration in quadrature,
    with its maximum at zero bow speed. This is an effective transition
    model, not an integration of the bow/string equations of motion.
    """
    drive = np.empty_like(t, dtype=float)
    ring = np.zeros_like(drive)
    friction = np.ones_like(drive)
    direction, last, index = 1., 0., 0
    for center, brake, recovery, level, pause in rows:
        start, resume = center-pause/2., center+pause/2.
        if not (np.isfinite(center) and start-brake >= last and 0 < brake <= .6
                and 0 < recovery <= .6 and -40. <= level <= 0. and 0 <= pause <= 1.):
            raise ValueError('invalid or overlapping bow turns')
        left, middle, right = np.searchsorted(t, (start-brake, start, resume+recovery))
        drive[index:left] = direction
        for sl, duration, stop in ((slice(left, middle), brake, True), (slice(middle, right), recovery, False)):
            distance = start-t[sl] if stop else t[sl]-resume
            speed = speed_fraction(distance/duration, stop)
            held = np.exp(-np.clip(t[sl]-start, 0., pause)/.075) if pause else 1.
            drive[sl] = (direction if stop else -direction)*speed
            ring[sl] = direction*10.**(level/20.)*(1.-speed**2)*held
            friction[sl] = speed+.34*(1.-speed)*held
        last, index = resume+recovery, right
        direction = -direction
    drive[index:] = direction
    return drive, ring, friction
