from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Song, SpectralBank, SpectralProfile, SpectralTone, Track
from notes.engine import RenderContext, Voice, render_score
from notes.ir import Score


def anchor(pitch, level):
    return SpectralProfile(pitch=pitch, reference_hz=440*2**((pitch-69)/12),
                           times=(0., .01, .5), ratios=(1., 2., 3., 4., 5.),
                           amplitudes=tuple((0., level*a, level*a*.25) for a in (1., .3, .1, .6, .2)),
                           noise_bands=((400., 1200.),), noise_rms=((0., .01*level, 0.),))


def bank(mix=0.):
    return SpectralBank(layers=((anchor(57, .1), anchor(69, .2)), (anchor(57, .3), anchor(69, .4))),
                        velocities=(.3, .9), formant_mix=mix)


def test_bilinear_power_and_exact_render_at_anchor():
    source = bank()
    mid = source.profile_at(63, .6)
    assert mid.amplitudes[0][1] == pytest.approx(np.sqrt(.075))
    assert mid.noise_rms[0][1] == pytest.approx(.01*np.sqrt(.075))
    assert source.profile_at(40, .1) is source.layers[0][0]
    v = Voice(440., 69., .5, .9, {})
    ctx = RenderContext(22050, 60)
    single = SpectralTone(profile=source.layers[1][1])
    np.testing.assert_array_equal(single.voice(v, ctx, np.random.default_rng(4)),
                                  source.voice(v, ctx, np.random.default_rng(4)))


def test_formant_warp_moves_energy_without_gain_or_endpoint_jumps():
    harmonic = bank().profile_at(63, .6)
    source = bank(1.)
    warped = source.profile_at(63, .6)
    assert warped.amplitudes[0] == harmonic.amplitudes[0]
    assert not np.allclose(warped.amplitudes[1:], harmonic.amplitudes[1:])
    np.testing.assert_allclose(np.sum(np.square(warped.amplitudes), axis=0),
                               np.sum(np.square(harmonic.amplitudes), axis=0))
    for pitch, step in [(57, 1e-8), (69, -1e-8)]:
        np.testing.assert_allclose(source.profile_at(pitch+step, .3).amplitudes,
                                   source.profile_at(pitch, .3).amplitudes, atol=1e-8)


def test_bank_roundtrip_preserves_intermediate_pitch_bend_and_noise():
    score = Song(Track('lead', bank(.7))(Note(64, .4, .55).param(pitch_points=((0., 0.), (.2, 1.)))),
                 bpm=60, sample_rate=22050).compile()
    direct = render_score(score).audio
    assert np.isfinite(direct).all() and np.max(abs(direct)) > .01
    np.testing.assert_array_equal(direct, render_score(Score.from_json(score.to_json())).audio)


def test_reject_incompatible_grid_and_malformed_layers():
    low, high = bank().layers
    with pytest.raises(ValueError, match='pitch axis'):
        replace(bank(), layers=(low, high[::-1]))
    with pytest.raises(ValueError, match='incompatible'):
        replace(bank(), layers=(low, (high[0], replace(high[1], times=(0., .2, .5)))))
    with pytest.raises(ValueError, match='velocities'):
        replace(bank(), velocities=(.8, .8))
    with pytest.raises(ValueError, match='formant_mix'):
        bank(float('nan'))


def test_independent_velocity_layers_use_their_own_neighbours_and_clamp():
    low, high = bank().layers
    source = replace(bank(), layers=(low[:1], high), independent_pitches=True)
    assert source.profile_at(65, .3) is low[0]
    assert source.profile_at(69, .9) is high[1]
    assert source.profile_at(63, .6).amplitudes[0][1] == pytest.approx(
        np.sqrt(.5*.1**2+.25*.3**2+.25*.4**2))
    assert SpectralBank(**{k: v for k, v in source.to_spec().items() if k != 'type'}) == source
    with pytest.raises(ValueError, match='pitch axis'):
        replace(source, layers=(low, high[::-1]))


def test_output_band_limit_matches_butterworth_and_preserves_passband():
    from scipy.signal import butter, sosfilt

    ctx = RenderContext(44100, 60)
    instrument = replace(bank(), output_lowpass=5200.)
    impulse = np.zeros(2048)
    impulse[0] = 1.
    actual = impulse.copy()
    for effect in instrument.inserts():
        actual = effect.process(actual, ctx)
    reference = sosfilt(butter(8, 5200., fs=ctx.sr, output='sos'), impulse)
    np.testing.assert_allclose(actual, reference, atol=1e-12)
    assert bank().inserts() == ()


def test_unison_adds_resolved_partner_without_changing_noise():
    p = SpectralProfile(times=(0., .01, 2.), amplitudes=((0., .2, .2),))
    v = Voice(440., 69., 2., .7, {})
    ctx = RenderContext(8000, 60)

    def render(profile, gain):
        source = SpectralBank(layers=((profile,),), unison_gain=gain, unison_cents=1200*np.log2(444/440))
        return source.voice(v, ctx, np.random.default_rng(1))[4000:12000]

    peaks = abs(np.fft.rfft(render(p, .2)))
    assert peaks[444]/peaks[440] == pytest.approx(.2)
    noise = replace(p, amplitudes=((0., 0., 0.),), noise_bands=((400., 800.),), noise_rms=((0., .01, .01),))
    np.testing.assert_array_equal(render(noise, .2), render(noise, 0.))
