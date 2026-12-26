import numpy as np
from notes.ears import spectral_profile


def test_one_requested_partial_works_with_both_knot_policies():
    sr = 8000
    audio = .1*np.sin(2*np.pi*220*np.arange(sr)/sr)
    for policy in ['fixed', 'adaptive']:
        profile = spectral_profile(audio, sr, 220., pitch=57, harmonics=1, knot_policy=policy)
        assert profile.ratios == (1.,)
        assert len(profile.amplitudes) == 1


def test_adaptive_knots_resolve_release_between_fixed_nodes():
    sr = 8000
    time = np.arange(4*sr)/sr
    envelope = np.exp(-time*.4)*np.exp(-np.maximum(time-2.1, 0)*10)
    audio = envelope*np.sin(2*np.pi*220*time)
    fixed = spectral_profile(audio, sr, 220., pitch=57, harmonics=2, normalize_rms=None)
    adaptive = spectral_profile(audio, sr, 220., pitch=57, harmonics=2,
                                normalize_rms=None, knot_policy='adaptive')
    grid = np.linspace(1.7, 3., 200)
    target = np.exp(-grid*.4)*np.exp(-np.maximum(grid-2.1, 0)*10)
    errors = [np.linalg.norm(np.interp(grid, p.times, p.amplitudes[0])-target) for p in [fixed, adaptive]]
    assert errors[1] < errors[0]*.2
    assert len(adaptive.times) == 16
    assert adaptive == spectral_profile(-audio, sr, 220., pitch=57, harmonics=2,
                                        normalize_rms=None, knot_policy='adaptive')
    assert fixed == spectral_profile(audio, sr, 220., pitch=57, harmonics=2,
                                     normalize_rms=None, knot_policy='fixed')
