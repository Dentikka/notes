"""Broad resonances of a small guitar combo and close microphone.

Fit on four groups of isolated P1 major triads in Guitar-TECHS (CC BY 4.0,
Pedroza et al.). See tools/combo_audit.py. Only bounded filter coefficients
are retained. The transfer includes the linear colour of the amplifier.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import sosfreqz

from notes.engine.dsp import biquad
from notes.engine.effects.speaker import _minimum_phase

# Overall dB, low corner, high corner, then peak filters (Hz, Q, dB).
GAIN = 9.9985
BASS = 159.9622
CUTOFF = 5515.2767
PEAKS = (
    (89.7033, 1.5251, -6.3261), (112.4916, 4.1327, -7.9776), (148.7455, 4.2390, 1.9998),
    (264.8447, 2.5774, -4.0571), (386.0633, 1.9623, -2.9915), (497.4141, 1.1469, -1.5170),
    (757.6975, 1.9969, -6.3485), (965.8930, .6007, -4.3841), (1207.5496, 6.8642, 2.0352),
    (1492.4763, 3.1790, -5.9593), (1907.0241, .6000, -8.2194), (2352.5373, 10.8659, -6.5071),
    (2583.0467, 8.6649, 3.7060), (3303.9445, 7.9489, 4.2371), (3689.7068, 11.9622, -4.3320),
    (4241.8193, 9.8096, -8.6311), (5052.3010, 1.0501, 6.4738),
)


# P2 small practice combo and close microphone. Estimated independently
# from isolated tones via tools/neck_cabinet_audit.py. Only magnitudes
# above the coherence threshold were used, never a measured phase or IR.
PRACTICE_GAIN, PRACTICE_BASS, PRACTICE_CUTOFF = -1.34545, 83.68496, 3230.28217
PRACTICE_PEAKS = (
    (108.76004, 6.27511, 2.46788), (133.89197, 2.42316, 3.28576), (193.09653, .86912, 1.16039),
    (267.8988, .55, .38815), (332.82603, 1.68102, -2.63903), (438.87384, .55, 1.40229),
    (682.65, 3.39319, 1.14146), (907.98, 3.10726, -2.58163), (1043.11012, 10.85805, 3.06434),
    (1242.68195, 14., -2.75142), (1534.50566, 10.57431, -8.02692), (2020.43488, 3.64137, -6.59457),
    (2634.59752, 9.98475, 1.91017), (3259.50078, 8.98115, 10.),
)


def response(hz, tone, *, practice=False):
    """Keep centres and bandwidths fixed in Hz across rendering rates."""
    fs = 48000
    if practice:
        gain, bass, cut, peaks = PRACTICE_GAIN, PRACTICE_BASS, PRACTICE_CUTOFF, PRACTICE_PEAKS
        q_bass, poles = .78, (.5412, 1.3066)
    else:
        gain, bass, cut, peaks = GAIN, BASS, CUTOFF, PEAKS
        q_bass, poles = .75, (.51764, .70711, 1.93185)
    sections = [np.r_[*biquad('highpass', bass, fs, q_bass)]]
    sections.extend(np.r_[*biquad('lowpass', cut, fs, q)] for q in poles)
    sections.extend(np.r_[*biquad('peak', f, fs, q, g)] for f, q, g in peaks)
    sections.append(np.r_[*biquad('highshelf', 2430., fs, .7, 15.*(tone-.5))])
    spectrum = sosfreqz(sections, worN=np.minimum(hz, fs/2), fs=fs)[1]
    return np.maximum(1e-7, 10.**(gain/20.)*abs(spectrum))


def combo_tail(practice: bool) -> float:
    # The 109 Hz resonance in the practice combo rings longer.
    return .135 if practice else .065


@lru_cache(maxsize=12)
def combo_ir(sr: int, tone: float, room: float, *, practice: bool = False) -> np.ndarray:
    """Generate minimum phase from the analytic curve. No stored impulse."""
    size = 1 << (max(4096, round(.4*sr))-1).bit_length()
    f = np.fft.rfftfreq(size, 1./sr)
    raw = _minimum_phase(response(f, tone, practice=practice))[:round(combo_tail(practice)*sr)]
    raw[-round(.012*sr):] *= np.linspace(1., 0., round(.012*sr))**2
    out = raw.copy()
    # Optional extra short early reflections. Use room=0 for calibration.
    for delay, gain in ((.0023, -.24), (.0057, .145), (.0092, .11), (.0164, -.072)):
        k = round(delay*sr)
        out[k:] += room*gain*raw[:-k]
    out.flags.writeable = False
    return out
