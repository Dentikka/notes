from dataclasses import replace

import numpy as np
import pytest
from notes import Cello, Note, Score, Song, Track, Violin, cat
from notes.engine import RenderContext, Voice, bow_texture, build_instrument, render_score

SR = 24000


def play(model, pitch=57, length=1.0, seed=271, rate=SR, touch=0.66, **params):
    v = Voice(440.0 * np.exp2((pitch - 69.0) / 12.0), pitch, length, touch, params)
    return model.voice(v, RenderContext(rate, 60.0), np.random.default_rng(seed))


@pytest.mark.parametrize("model", [Cello.stopped(), Cello.open_strings(), Violin.concert(), Violin()])
def test_opt_in_and_note_reset(model):
    key = 65 if isinstance(model, Violin) else 47
    assert "bow_texture" not in model.to_spec() and "cello_model" not in model.to_spec()
    a = play(model, key)
    b = replace(model, bow_texture=1.0)
    y = play(b, key)
    assert np.std(a - y) > 0.0001
    np.testing.assert_array_equal(a, play(b, key, bow_texture=0.0))
    np.testing.assert_array_equal(y, play(model, key, bow_texture=1.0))
    assert build_instrument(b.to_spec()) == b
    assert not np.any(play(b, key, touch=0.0))


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
def test_short_and_high_notes(rate):
    for model, k in ((Cello.chamber(), 73), (Violin.concert(bow_texture=0.85), 93)):
        for t in (0.0, 0.001, 0.128):
            y = play(model, k, t, rate=rate)
            assert np.all(np.isfinite(y))
            assert len(y) == round(rate * t) + round(rate * model.release)
            assert abs(y[-1]) < 1.0e-6
    m = Cello.open_strings(cello_model="chamber", bow_texture=0.8)
    np.testing.assert_array_equal(play(m, 43, 0.4, rate=rate), play(m, 43, 0.4, rate=rate))
    assert build_instrument(m.to_spec()) == m


def test_chamber_uses_pressure_control_and_respects_silence():
    m = Cello.chamber()
    assert m.cello_model == "chamber" and m.bow_texture == 1.0 and not m.vibrato
    assert build_instrument(m.to_spec()) == m
    dry = play(m, 48, bow_noise=0.0)
    assert np.std(dry - play(m, 48)) > 1.0e-5
    np.testing.assert_array_equal(dry, play(m, 48, bow_noise=0.0, bow_noise_seed=937))
    assert not np.any(play(m, 48, touch=0.0))
    assert np.std(dry - play(m, 48, bow_noise=0.0, seed=307)) > 1.0e-6


def test_body_phase_preserves_energy():
    u = np.zeros(SR)
    u[0] = 1.0
    h = bow_texture.disperse(u, SR)
    assert not np.array_equal(u, h)
    np.testing.assert_allclose(abs(np.fft.rfft(h)), 1.0, atol=2.0e-11, rtol=0.0)


def test_arco_is_optional_and_preserves_explicit_controls():
    assert "bow_detail" not in Cello.stopped().to_spec()
    model = Cello.arco(pressure=.61, bow_noise=.01)
    assert model.pressure == .61 and model.bow_noise == .01
    assert model.vibrato == 0. and model.bow_detail == model.bow_texture == 1.
    assert build_instrument(model.to_spec()) == model
    old = replace(model, bow_detail=0.)
    np.testing.assert_array_equal(play(model, bow_texture=0.), play(old, bow_texture=0.))
    assert not np.array_equal(play(model), play(old))
    assert not play(model, touch=0.).any()


@pytest.mark.parametrize("detail", [0., 1.])
def test_later_release_does_not_move_earlier_control_knots(detail):
    def curve(length):
        t = np.arange(round(SR * length)) / SR
        return bow_texture.variations(
            t, np.full_like(t, 220.0), 0.7, 1.0, np.random.default_rng(26), cello=True, concert=False, detail=detail
        )

    first, second = curve(1.02), curve(2.4)
    for name in ("pitch", "gain", "rosin", "level"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name)[: len(first.time)])
    assert np.ptp(first.pitch) > 0.2
    assert np.std(first.gain[:, 1]) > 1.0e-4
    assert np.std(first.gain[:, 16]) > np.std(first.gain[:, 0])
    assert abs(np.corrcoef(first.gain[:, 6], first.gain[:, 7])[0, 1]) < 0.98


@pytest.mark.parametrize(
    "model,keys", [(Cello.chamber(), (43, 50, 45)), (Cello.arco(), (44, 51, 45)),
                   (Violin.concert(bow_texture=1.0), (62, 69, 67))]
)
def test_connected_pitch_and_reversal_keep_their_timing(model, keys):
    a, b, c = keys
    phrase = cat(Note(a, 0.4, 0.5), Note(b, 0.5, 0.75).rebow(brake=0.060, recovery=0.075), Note(c, 0.3, 0.58))
    phrase = phrase.slur("arc", transition=0.018).bow_dynamics([(0.0, -3.0), (0.6, 2.0), (1.0, -4.0)])
    s = Song(Track("bow", model)(phrase), tempo=[(0, 60), (0.7, 103)], seed=7, sample_rate=SR, loudness=None).compile()
    assert len(s.events) == 3 and float(s.events[-1].time) == 0.9
    y = render_score(s, workers=1).audio
    assert np.std(y) > 0.0001 and np.isfinite(y).all()
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json()), workers=1).audio)


@pytest.mark.parametrize("bad", [True, "1", None, -1.0, 1.01, np.inf, np.nan])
def test_invalid_texture(bad):
    with pytest.raises(ValueError, match="bow_detail"):
        Cello.arco(bow_detail=bad)
    with pytest.raises(ValueError, match="bow_texture"):
        Cello.stopped(bow_texture=bad)
    with pytest.raises(ValueError, match="bow_texture"):
        play(Violin.concert(), 65, bow_texture=bad)


def test_concert_fixed_grain_stays_fixed_and_no_unknown_profiles():
    fixed = Violin.concert(bow_grain=0.0, vibrato=0.0, bow_noise=0.0)
    np.testing.assert_array_equal(play(fixed, 69), play(fixed, 69, bow_texture=1.0))
    with pytest.raises(ValueError, match="cello_model"):
        Cello(cello_model="unknown")
