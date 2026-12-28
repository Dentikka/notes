"""Broad resonances of a small guitar combo and close microphone.

Fit on four groups of isolated P1 major triads in Guitar-TECHS (CC BY 4.0,
Pedroza et al.). See tools/combo_audit.py. Only bounded filter coefficients
are retained. The transfer includes the linear colour of the amplifier.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import lfilter, sosfreqz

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


# Magnitude fit on 79 isolated EG-IPT neck pickup transitions, DI to
# dynamic mic. Marco Fiorini, Nicolas Brochec, Joakim Borg, Riccardo
# Pasini, CC BY 4.0, https://zenodo.org/records/15205644
# Only parametric EQ coefficients. No captured phase or impulse.
STACK_GAIN, STACK_BASS, STACK_CUTOFF = 1.64629, 142, 5154.16702
STACK_PEAKS = (
    (101.64328, 4.78486, 5.75894),
    (122.40000, 2.27408, 5.54577),
    (184.41071, 0.97451, 2.23758),
    (245.97693, 2.61733, 1.88371),
    (315.89733, 2.68982, -0.43015),
    (394.10979, 14.00000, -4.08867),
    (475.16621, 3.72668, -5.89866),
    (599.88212, 4.27839, -6.29135),
    (685.72306, 1.49016, -2.02703),
    (800.26129, 3.66940, -8.56267),
    (984.23352, 14.00000, -5.40294),
    (1119.88865, 14.00000, -14.00000),
    (1198.17437, 6.06951, 12.00742),
    (1229.52570, 14.00000, -12.00455),
    (1352.52095, 8.49445, -4.24080),
    (1557.27225, 3.48333, -2.30901),
    (1858.51123, 14.00000, -4.31468),
    (2290.23600, 2.94362, 7.13034),
    (2647.26513, 0.55000, 2.27350),
    (3280.74092, 6.25835, 6.84565),
    (4114.59015, 14.00000, 4.76503),
    (4602.99033, 9.74403, 3.98804),
    (5007.72912, 9.73382, -7.13142),
    (5193.46694, 14.00000, 2.60864),
    (6834.99292, 0.55000, 8.37367),
)


# Relative colour of the ribbon and dynamic paths, estimated on 40 paired
# EG-IPT HB-neck exercises (Fiorini, Brochec, Borg and Pasini, CC BY 4.0).
# https://zenodo.org/records/15205644. No recorded impulses or phase tables.
RIBBON_PEAKS = (
    (76.500, 1.340, 13.276), (238.613, 3.062, -2.592), (412.664, 2.555, 4.541),
    (635.186, 1.785, 7.192), (742.910, 12., -4.761), (769.734, 9.277, 3.735),
    (1164.317, 8.083, -9.512), (1392.307, 4.389, -5.231), (1583.314, 12., 5.635),
    (1701.201, 12., -7.869), (2268.637, 3.191, -4.344), (2430., .677, 7.569),
    (3395.317, 12., -2.759), (4973.856, 12., 5.687),
)


def response(hz, tone, *, practice=False, stack=False, ribbon=False):
    """Keep centres and bandwidths fixed in Hz across rendering rates."""
    fs = 48000
    if stack:
        gain, bass, cut, peaks = STACK_GAIN, STACK_BASS, STACK_CUTOFF, STACK_PEAKS
        q_bass, poles = .93, (.51764, .70711, 1.93185)
    elif practice:
        gain, bass, cut, peaks = PRACTICE_GAIN, PRACTICE_BASS, PRACTICE_CUTOFF, PRACTICE_PEAKS
        q_bass, poles = .78, (.5412, 1.3066)
    else:
        gain, bass, cut, peaks = GAIN, BASS, CUTOFF, PEAKS
        q_bass, poles = .75, (.51764, .70711, 1.93185)
    sections = [np.r_[*biquad('highpass', bass, fs, q_bass)]]
    sections.extend(np.r_[*biquad('lowpass', cut, fs, q)] for q in poles)
    sections.extend(np.r_[*biquad('peak', f, fs, q, g)] for f, q, g in peaks)
    if ribbon:
        if not stack or practice:
            raise ValueError('ribbon requires the stack response')
        gain -= 5.
        sections.extend(np.r_[*biquad('peak', f, fs, q, g)] for f, q, g in RIBBON_PEAKS)
        sections.append(np.r_[*biquad('highshelf', 5050., fs, .7, -.625)])
    sections.append(np.r_[*biquad('highshelf', 2430., fs, .7, 15.*(tone-.5))])
    spectrum = sosfreqz(sections, worN=np.minimum(hz, fs/2), fs=fs)[1]
    return np.maximum(1e-7, 10.**(gain/20.)*abs(spectrum))


def combo_tail(practice: bool, stack: bool = False, *, mic_phase: bool = False) -> float:
    if mic_phase:
        return .175
    # The 109 Hz resonance in the practice combo rings longer.
    return .135 if practice or stack else .065


def _mic_phase(raw, sr, *, ribbon=False):
    """Analytic excess phase of the EG-IPT stack, estimated on 79 DI/mic pairs."""
    # Reverse the denominator of a resonant section to preserve its magnitude.
    v = np.tan(np.pi * 77.15 / sr)
    a = [1 + v/.757 + v*v, 2*(v*v - 1), 1 - v/.757 + v*v]
    wave = lfilter(a[::-1], a, raw)
    # Split the path delay into whole samples and a first-order all-pass.
    # Keep the latter near one sample so its pole stays far from the unit circle.
    lag = (.00100674 if ribbon else .00042874) * sr
    whole = round(lag) - 1
    fraction = lag - whole
    k = (1 - fraction)/(1 + fraction)
    wave = lfilter([k, 1.], [1., k], wave)
    return np.pad(wave, (whole, 0))[:len(raw)]


@lru_cache(maxsize=12)
def combo_ir(sr: int, tone: float, room: float, *, practice: bool = False, stack: bool = False,
             mic_phase: bool = False, ribbon: bool = False) -> np.ndarray:
    """Generate the analytic response, optionally including the stack microphone path."""
    size = 1 << (max(4096, round(.4*sr))-1).bit_length()
    f = np.fft.rfftfreq(size, 1./sr)
    curve = response(f, tone, practice=practice, stack=stack, ribbon=ribbon)
    raw = _minimum_phase(curve)[:round(combo_tail(practice, stack)*sr)]
    raw[-round(.012*sr):] *= np.linspace(1., 0., round(.012*sr))**2
    out = raw.copy()
    # Optional extra short early reflections. Use room=0 for calibration.
    for delay, gain in ((.0023, -.24), (.0057, .145), (.0092, .11), (.0164, -.072)):
        k = round(delay*sr)
        out[k:] += room*gain*raw[:-k]
    if mic_phase:
        if not stack or practice:
            raise ValueError('mic_phase requires the stack response')
        # Rotate the complete, tapered response. Allow the all-pass to
        # ring out instead of windowing away its low-frequency energy.
        n = round(combo_tail(practice, stack, mic_phase=True)*sr)
        out = _mic_phase(np.pad(out, (0, n-len(out))), sr, ribbon=ribbon)
    out.flags.writeable = False
    return out
