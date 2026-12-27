"""Estimate a coarse magnitude profile; recordings never become render carriers."""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls
from scipy.signal import butter, sosfiltfilt, sosfreqz

from notes.ears.note_profile import profile_note
from notes.engine.spectral import SpectralProfile


def analysis_band(audio: np.ndarray, sr: int, cutoff: float | None, expected_hz: float) -> np.ndarray:
    """Apply the same zero-phase high-pass to both sides of a timbre comparison."""
    if cutoff is None:
        return audio
    if not np.isfinite(cutoff) or not 0 < cutoff < expected_hz/4:
        raise ValueError('analysis highpass must be positive and below one quarter of the known fundamental')
    return sosfiltfilt(butter(4, cutoff, fs=sr, btype='highpass', output='sos'), audio)


def spectral_profile(audio: np.ndarray, sr: int, expected_hz: float, *, pitch: float,
                     harmonics: int = 32, normalize_rms: float | None = .02,
                     knot_policy: str = 'fixed', noise_estimator: str = 'band_rms',
                     cap_noise_energy: bool = False, demod_boundary: str = 'legacy') -> SpectralProfile:
    """Analyze one known steady mono note into <=16 magnitude knots per component.

    Complex demodulation estimates magnitudes and residual noise energy only;
    neither measured phases nor residual waveform leave this function. Default
    normalization uses RMS .1-.3s; None retains input amplitude. The four broad
    noise bands are approximate, not a calibrated model of an instrument body.
    No automatic onset correction or cross-note/velocity transfer is inferred.
    """
    if knot_policy not in ('fixed', 'adaptive'):
        raise ValueError('knot_policy must be fixed or adaptive')
    if noise_estimator not in ('band_rms', 'power_fit'):
        raise ValueError('noise_estimator must be band_rms or power_fit')
    if not isinstance(cap_noise_energy, bool):
        raise ValueError('cap_noise_energy must be boolean')
    if demod_boundary not in ('legacy', 'zero'):
        raise ValueError('demod_boundary must be legacy or zero')
    if np.iscomplexobj(audio):
        raise ValueError('spectral analysis requires real mono audio')
    x = np.asarray(audio, dtype=float)
    if (x.ndim != 1 or not np.isfinite(x).all() or not isinstance(sr, (int, np.integer))
            or isinstance(sr, bool) or sr < 8000 or len(x) < .4*sr
            or not np.isfinite([expected_hz, pitch]).all() or not 20 <= expected_hz < sr/4
            or not isinstance(harmonics, int) or isinstance(harmonics, bool) or not 1 <= harmonics <= 32):
        raise ValueError('spectral analysis requires >=.4s finite mono audio, valid pitch/rate and 1..32 harmonics')
    level = float(np.sqrt(np.mean(x[round(.1*sr):round(.3*sr)]**2)))
    if level < 1e-8:
        raise ValueError('spectral analysis requires an audible .1-.3s anchor')
    if normalize_rms is not None:
        if not np.isfinite(normalize_rms) or normalize_rms <= 0:
            raise ValueError('normalize_rms must be positive or None')
        x = x*(normalize_rms/level)
    measured = profile_note(x, sr, expected_hz, harmonics=max(2, harmonics),
                            partial_mode='tracked', analysis_window=.12)
    if not measured.frequency_supported:
        raise ValueError('spectral analysis could not support the intended fundamental')
    frequencies = np.unique(np.r_[measured.f0, measured.partial_hz[1:harmonics]])
    end = len(x)/sr-.05
    knots = np.array([0., .008, .02, .05, .1, .2, .4, .8, 1.6, 3.2, 5., 7., 9., 11., 13.])
    knots = np.r_[knots[knots < end], end]
    if knot_policy == 'adaptive':
        knots = np.unique(np.r_[np.linspace(0., end, 400), knots])

    def values(signal: np.ndarray) -> tuple[float, ...]:
        result = []
        for time in knots:
            lo = max(0, round((time-.012)*sr))
            hi = min(len(signal), max(lo+1, round((time+.012)*sr)))
            result.append(float(np.median(signal[lo:hi])))
        result[0] = 0.
        return tuple(result)

    lowpass = butter(4, min(25., .15*measured.f0), fs=sr, output='sos')
    t = np.arange(len(x))/sr
    reconstruction = np.zeros(len(x))
    amplitudes = []
    for frequency in frequencies:
        carrier = np.exp(2j*np.pi*frequency*t)
        baseband = x*carrier.conj()
        if demod_boundary == 'zero':
            margin = round(.5*sr)
            envelope = sosfiltfilt(lowpass, np.pad(baseband, margin))[margin:-margin]
        else:
            envelope = sosfiltfilt(lowpass, baseband)
        reconstruction += 2*(envelope*carrier).real
        amplitudes.append(values(2*abs(envelope)))
    residual = x-reconstruction
    bands, noise = [], []
    for low, upper in ((40., 250.), (250., 1000.), (1000., 4000.), (4000., 9000.)):
        high = min(upper, .45*sr)
        if low >= high:
            continue
        band = sosfiltfilt(butter(2, [low, high], fs=sr, btype='bandpass', output='sos'), residual)
        power = sosfiltfilt(butter(2, 20., fs=sr, output='sos'), band*band)
        noise.append(values(np.sqrt(np.maximum(power, 0.))))
        bands.append((low, high))
    if knot_policy == 'adaptive':
        curves = np.asarray([*amplitudes, *noise])
        energy = np.linalg.norm(curves, axis=0)
        scale = np.maximum(energy, .02*energy.max()+1e-30)
        selected = sorted({0, len(knots)-1, *(int(np.argmin(abs(knots-t))) for t in [.008, .02, .05, .1, .2])})
        while len(selected) < 16:
            approximation = np.array([np.interp(knots, knots[selected], row[selected]) for row in curves])
            error = np.linalg.norm(curves-approximation, axis=0)/scale
            error[selected] = -1.
            selected.append(int(np.argmax(error)))
            selected.sort()
        knots = knots[selected]
        amplitudes = [tuple(row[selected]) for row in curves[:len(amplitudes)]]
        noise = [tuple(row[selected]) for row in curves[len(amplitudes):]]
    if noise_estimator == 'power_fit':
        # Analysis is zero-phase (|H|^4 power), synthesis is causal (|H|^2).
        # Keep the same envelope knots, isolating noise from tone interpolation.
        responses = np.array([abs(sosfreqz(butter(2, band, fs=sr, btype='bandpass', output='sos'),
                                           worN=32768, fs=sr)[1])**2 for band in bands])
        matrix = (responses**2)@responses.T/np.sum(responses, axis=1)[None, :]
        observed = np.asarray(noise)**2
        powers = np.array([nnls(matrix, column)[0] for column in observed.T]).T
        noise = [tuple(row) for row in np.sqrt(powers)]
    if cap_noise_energy:
        bounds = []
        for time in knots:
            lo = max(0, round((time-.012)*sr))
            hi = min(len(x), max(lo+1, round((time+.012)*sr)))
            bounds.append(float(np.sqrt(np.mean(x[lo:hi]**2))))
        curves = np.asarray(noise)
        scale = np.minimum(1., np.asarray(bounds)/np.maximum(np.linalg.norm(curves, axis=0), 1e-30))
        noise = [tuple(row*scale) for row in curves]
    return SpectralProfile(pitch=pitch, reference_hz=measured.f0,
                           ratios=tuple(frequencies/measured.f0), times=tuple(knots),
                           amplitudes=tuple(amplitudes), noise_rms=tuple(noise), noise_bands=tuple(bands))
