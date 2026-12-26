import numpy as np
from notes.ears import spectral_profile


def test_zero_boundary_has_supported_interior_and_no_polarity_dependence():
    sr = 8000
    time = np.arange(2*sr)/sr
    audio = .1*np.sin(2*np.pi*110*time+.6)
    legacy = spectral_profile(audio, sr, 110., pitch=45, harmonics=2, normalize_rms=None)
    assert legacy == spectral_profile(audio, sr, 110., pitch=45, harmonics=2,
                                      normalize_rms=None, demod_boundary='legacy')
    zero = spectral_profile(audio, sr, 110., pitch=45, harmonics=2,
                            normalize_rms=None, demod_boundary='zero')
    assert zero == spectral_profile(-audio, sr, 110., pitch=45, harmonics=2,
                                    normalize_rms=None, demod_boundary='zero')
    assert abs(np.interp(.4, zero.times, zero.amplitudes[0])-.1) < .001
    assert np.isfinite(zero.noise_rms).all()
    assert zero.times == legacy.times and zero.ratios == legacy.ratios
