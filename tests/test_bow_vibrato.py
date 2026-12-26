import numpy as np
import pytest
from notes import Cello, Note, Song, Track, Violin
from notes.ears.vibrato import measure_vibrato
from notes.engine import RenderContext, Voice, render_score
from notes.engine.bow_phrase import bowed_vibrato
from notes.ir import Score

SR = 22050


def test_linear_speed_ramp_integrates_phase_and_holds_into_release():
    time = np.arange(2*SR)/SR
    result = bowed_vibrato(((0., 1., 1.), (1., 1., 1.5)), time, 1., .2, 4., 0.)
    cycles = np.where(time < 1., 4*time+time**2, 5+6*(time-1))
    np.testing.assert_allclose(result, .2*np.sin(2*np.pi*cycles), atol=1e-10)


@pytest.mark.parametrize('cls,hz', [(Violin, 440.), (Cello, 110.)])
def test_measured_vibrato_and_nonvibrato_control(cls, hz):
    profile = ((0., 1., 1.), (1., 1., 1.))
    v = Voice(hz, 69., 2., .7, {})
    for depth in (0., .18):
        source = cls(vibrato_profile=profile, vibrato_rate=5.8, vibrato=depth)
        wave = source.voice(v, RenderContext(SR, 60), np.random.default_rng(42))
        windows = measure_vibrato(wave, SR, hz, start=.15, end=2.)
        for w in windows:
            if depth:
                assert w.rate_hz == pytest.approx(5.8, abs=.12)
                assert w.depth_cents == pytest.approx(18., abs=1.5)
            else:
                assert w.rate_hz is None and w.depth_cents is None


def test_profile_survives_slur_json_and_per_note_bypass():
    inst = Cello(vibrato_profile=((0., 0., .8), (.35, 1., 1.), (1., .3, 1.15)))
    phrase = (Note(48, .6) + Note(53, .9)).slur()
    score = Song(Track('vc', inst)(phrase), sample_rate=16000).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    v = Voice(110., 45., .8, .65, {'vibrato_profile': []})
    a, b = [s.voice(v, RenderContext(16000, 60), np.random.default_rng(7)) for s in (inst, Cello())]
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('profile', [((.5, 1, 1), (.5, .2, 1)), ((0, -1, 1),), ((1, 0, np.nan),), ((0, 0, 0),)])
def test_bad_profiles(profile):
    with pytest.raises(ValueError, match='vibrato_profile'):
        Violin(vibrato_profile=profile)
