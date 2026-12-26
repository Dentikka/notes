from dataclasses import replace

import numpy as np
from notes import SpectralTone
from notes.ears import spectral_profile
from notes.engine import RenderContext, Voice
from scipy.signal import butter, sosfilt, sosfiltfilt


def test_noise_power_fit_preserves_tones_knots_and_legacy_default():
    sr = 16000
    time = np.arange(sr)/sr
    audio = .1*np.sin(2*np.pi*220*time)+np.random.default_rng(42).normal(0, .02, sr)
    for policy in ['fixed', 'adaptive']:
        old = spectral_profile(audio, sr, 220., pitch=57, harmonics=3, knot_policy=policy)
        explicit = spectral_profile(audio, sr, 220., pitch=57, harmonics=3,
                                    knot_policy=policy, noise_estimator='band_rms')
        new = spectral_profile(audio, sr, 220., pitch=57, harmonics=3,
                               knot_policy=policy, noise_estimator='power_fit')
        assert old == explicit
        assert old.amplitudes == new.amplitudes and old.times == new.times and old.ratios == new.ratios
        assert new.noise_rms != old.noise_rms
        assert np.isfinite(new.noise_rms).all() and np.min(new.noise_rms) >= 0


def known_noise_control():
    sr = 16000
    time = np.arange(3*sr)/sr
    bands = [(40., 250.), (250., 1000.), (1000., 4000.), (4000., 7200.)]
    rng = np.random.default_rng(42)
    noise = np.zeros(len(time))
    for band, level in zip(bands, [.002, .02, .012, .008], strict=True):
        sos = butter(2, band, fs=sr, btype='bandpass', output='sos')
        signal = sosfilt(sos, rng.normal(size=len(time)))
        noise += level*signal/np.sqrt(np.mean(signal[sr//2:]**2))
    reference = .2*np.sin(2*np.pi*80*time)+noise

    def band_powers(signal):
        return np.array([np.mean(sosfiltfilt(butter(2, band, fs=sr, btype='bandpass', output='sos'),
                                            signal)[sr//2:5*sr//2]**2) for band in bands])

    target = band_powers(noise)
    rows = {}
    for mode in ['band_rms', 'power_fit']:
        profile = spectral_profile(reference, sr, 80., pitch=39, harmonics=1,
                                   normalize_rms=None, noise_estimator=mode)
        noise_only = replace(profile, amplitudes=tuple((0.,)*len(profile.times) for _ in profile.ratios))
        audio = SpectralTone(profile=noise_only).voice(Voice(80., 39., 3., .7, {}),
                                                     RenderContext(sr, 60), np.random.default_rng(271))
        actual = band_powers(audio)
        rows[mode] = {'relative_band_power_MAE': float(np.mean(abs(actual-target)/target)),
                      'actual_band_powers': actual.tolist(), 'target_band_powers': target.tolist()}
    return rows


def test_noise_cap_preserves_tones_and_bounds_knot_power():
    sr = 8000
    time = np.arange(2*sr)/sr
    audio = .1*np.sin(2*np.pi*110*time)*np.minimum(time/.1, 1.)
    old = spectral_profile(audio, sr, 110., pitch=45, harmonics=8, normalize_rms=None,
                           knot_policy='adaptive')
    capped = spectral_profile(audio, sr, 110., pitch=45, harmonics=8, normalize_rms=None,
                              knot_policy='adaptive', cap_noise_energy=True)
    assert old.amplitudes == capped.amplitudes and old.times == capped.times and old.ratios == capped.ratios
    for i, t in enumerate(capped.times):
        lo = max(0, round((t-.012)*sr))
        hi = min(len(audio), max(lo+1, round((t+.012)*sr)))
        assert np.linalg.norm(np.asarray(capped.noise_rms)[:, i]) <= np.sqrt(np.mean(audio[lo:hi]**2))+1e-14
    assert old == spectral_profile(audio, sr, 110., pitch=45, harmonics=8, normalize_rms=None,
                                   knot_policy='adaptive', cap_noise_energy=False)


def test_noise_power_fit_on_independently_generated_known_coloured_noise():
    rows = known_noise_control()
    assert rows['power_fit']['relative_band_power_MAE'] < rows['band_rms']['relative_band_power_MAE']
    assert rows['power_fit']['relative_band_power_MAE'] < .15
