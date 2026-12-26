import numpy as np
import pytest
from notes import ElectricGuitar, Note, Song, SpectralBank, SpectralGuide, Track
from notes.engine import RenderContext, render_score
from notes.ir import Score

CTX = RenderContext(22050, 60)


@pytest.mark.parametrize('length', [1, 200, 4096, 105009])
def test_guide_reconstructs_edges_and_block_boundaries(length):
    x = np.random.default_rng(42).normal(size=(2, length))
    effect = SpectralGuide(bank=SpectralBank())
    for guide in (x*.2, x*0):
        np.testing.assert_allclose(effect.process(x, CTX, guide=guide), x, atol=1e-11)
    silence = np.zeros_like(x)
    np.testing.assert_array_equal(effect.process(silence, CTX, guide=x), silence)


def test_guide_changes_balance_without_injecting_target_or_breaking_pan():
    t = np.arange(CTX.sr*4)/CTX.sr
    wave = np.sin(2*np.pi*220*t) + np.sin(2*np.pi*1800*t)
    x = np.stack([wave, -.3*wave])
    target = np.sin(2*np.pi*220*t) + .5*np.sin(2*np.pi*3400*t)
    effect = SpectralGuide(bank=SpectralBank(), limit_db=6.)
    y = effect.process(x, CTX, guide=target[None])
    np.testing.assert_allclose(y[1], -.3*y[0], atol=1e-12)
    spectrum = abs(np.fft.rfft(y[0, CTX.sr:2*CTX.sr]))
    assert spectrum[220] > 2*spectrum[1800]
    assert spectrum[3400] < .001*spectrum[220]
    assert spectrum[1800]/(CTX.sr/2) == pytest.approx(10**(-6/20), rel=.01)


def test_guide_works_on_polyphonic_amp_sum_and_survives_json():
    chord = (Note('E2', .6) | Note('B2', .6)).shift(.25)

    def score(fx):
        return Song(Track('lead', ElectricGuitar(), fx=fx)(chord), sample_rate=22050,
                    loudness=None, bpm=60).compile()

    guide = SpectralBank()
    plain = render_score(score(())).audio
    bypass = render_score(score((SpectralGuide(bank=guide, amount=0.),))).audio
    np.testing.assert_array_equal(plain, bypass)
    active = score((SpectralGuide(bank=guide),))
    audio = render_score(active).audio
    assert np.isfinite(audio).all() and not np.array_equal(audio, plain)
    np.testing.assert_array_equal(audio, render_score(Score.from_json(active.to_json())).audio)


def test_bad_guide_and_unaligned_input_are_rejected():
    with pytest.raises(ValueError):
        SpectralGuide(bank=ElectricGuitar())
    with pytest.raises(ValueError):
        SpectralGuide(limit_db=100.)
    with pytest.raises(ValueError, match='aligned'):
        SpectralGuide(bank=SpectralBank()).process(np.zeros((1, 100)), CTX, guide=np.zeros((1, 80)))


def test_guide_follows_relative_dynamics_independently_of_timbre_and_gain():
    t = np.arange(4*CTX.sr)/CTX.sr
    x = np.sin(2*np.pi*330*t)[None]
    guide = x*np.where(t < 2., 1., .25)
    fx = SpectralGuide(bank=SpectralBank(), amount=0., level_amount=.5)
    y = fx.process(x, CTX, guide=guide)
    np.testing.assert_allclose(fx.process(x, CTX, guide=guide*.03), y, atol=1e-11)
    np.testing.assert_allclose(fx.process(x, CTX, guide=guide*0), x, atol=1e-11)
    first, last = (np.linalg.norm(y[:, (t > a) & (t < a+.5)]) for a in (.5, 3.))
    assert last/first == pytest.approx(.5, rel=1e-5)
    with pytest.raises(ValueError, match='level_amount'):
        SpectralGuide(level_amount=1.1)
