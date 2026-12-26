import numpy as np
from notes.ears import spectral_profile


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
