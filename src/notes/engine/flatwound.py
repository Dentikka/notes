"""Additional bridge colouring for the flat-wound chord voice.

These effective gains and corners include the different wire, pickup and
playing style in Guitar-TECHS P1. They are not measurements of individual
components or parameters for all flat-wound strings.
"""
from __future__ import annotations

from notes.engine.dsp import db_to_gain, filt

# String one (high E) first. See tools/combo_audit.py for the joint
# calibration of six low-pass filters and the pickup resonance correction.
CORNERS = (2418.8621, 690.4565, 945.9279, 602.6600, 1346.2567, 1112.4781)
GAINS_DB = (-16.3531, -8.9036, -15.9615, -13.1906, -15.8953, -17.2910)
Q = .49516
DIP = (3612.13934, 2.87054, -15.)


def flatwound_load(x, index, sr):
    """Filter each vibration before the shared pickup and nonlinear stage."""
    if not x.size:
        return x
    y = filt(x, 'lowpass', CORNERS[index], sr, Q)
    # The full fitted dip removes too much upper energy on ringing chords.
    # Retain half its dB depth before the shared bridge resonance.
    hz, q, gain = DIP
    return db_to_gain(GAINS_DB[index])*filt(y, 'peak', hz, sr, q, .5*gain)
