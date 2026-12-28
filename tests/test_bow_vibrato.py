import numpy as np
import pytest
from notes import Cello, Note, Song, Track, Violin
from notes.ears.vibrato import measure_vibrato, measure_vibrato_cycles
from notes.engine import RenderContext, Voice, render_score
from notes.engine.bow_phrase import bowed_vibrato, finger_phase
from notes.ir import Score

SR = 22050


def test_finger_phase_is_smooth_bounded_and_independent_of_bow_noise():
    phase = np.linspace(0., 500., 100001)
    rng = np.random.default_rng(128)
    warped = finger_phase(phase, 1., rng)
    assert warped[0] == 0. and np.max(abs(warped-phase)) < .55
    ratio = np.diff(warped)/np.diff(phase)
    assert np.min(ratio) > .929 and np.max(ratio) < 1.071 and np.std(ratio) > .01
    np.testing.assert_array_equal(warped[:120], finger_phase(phase[:120], 1., rng))
    assert rng.normal() == np.random.default_rng(128).normal()


@pytest.mark.parametrize("cls,key", [(Cello, 45), (Violin, 69)])
def test_cycle_detection_and_bypass(cls, key):
    hz = 440.*2**((key-69)/12)
    def play(amount, **kw):
        source = cls(vibrato=.18, vibrato_rate=5., vibrato_wander=amount)
        v = Voice(hz, key, 2.8, .7, kw)
        return source.voice(v, RenderContext(SR, 60), np.random.default_rng(47))
    base = play(0.)
    new = play(1.)
    np.testing.assert_array_equal(base, play(1., vibrato_wander=0.))
    np.testing.assert_array_equal(new[:round(.2*SR)], base[:round(.2*SR)])
    fixed, varied = [measure_vibrato_cycles(y[SR//2:round(2.7*SR)], SR, hz) for y in (base, new)]
    assert fixed.count >= 8 and varied.count >= 8
    assert varied.rate_hz == pytest.approx(5., abs=.3)
    assert varied.depth_cents == pytest.approx(fixed.depth_cents, abs=1.)
    assert varied.rate_change_hz > fixed.rate_change_hz+.03
    assert measure_vibrato_cycles(play(1., vibrato=0.), SR, hz) is None


def test_finger_controls_validate():
    for bad in (True, 1., 5., np.nan):
        with pytest.raises(ValueError, match='min_rate'):
            measure_vibrato_cycles(np.zeros(2*SR), SR, 110., min_rate=bad)
    with pytest.raises(ValueError):
        measure_vibrato_cycles(np.ones(100), SR, 110.)
    assert measure_vibrato_cycles(np.zeros(2*SR), SR, 110.) is None
    assert 'vibrato_wander' not in Cello().to_spec()
    for x in (True, -.1, 1.1, np.nan):
        with pytest.raises(ValueError, match='vibrato_wander'):
            Cello(vibrato_wander=x)


def test_slow_vibrato_cycles():
    t = np.arange(5*SR)/SR
    hz = 220.*np.exp2(.15*np.sin(2*np.pi*2.15*t)/12.)
    x = np.sin(np.cumsum(hz)*2*np.pi/SR)
    assert measure_vibrato_cycles(x, SR, 220.) is None
    q = measure_vibrato_cycles(x, SR, 220., min_rate=1.6)
    assert q.rate_hz == pytest.approx(2.15, abs=.05)
    assert q.depth_cents == pytest.approx(15., abs=3.)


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
    inst = Cello(vibrato_profile=((0., 0., .8), (.35, 1., 1.), (1., .3, 1.15)), vibrato_wander=.7)
    phrase = (Note(48, .6) + Note(53, .9)).slur()
    score = Song(Track('vc', inst)(phrase), sample_rate=16000).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    v = Voice(110., 45., .8, .65, {'vibrato_profile': [], 'vibrato_wander': 0.})
    a, b = [s.voice(v, RenderContext(16000, 60), np.random.default_rng(7)) for s in (inst, Cello())]
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('profile', [((.5, 1, 1), (.5, .2, 1)), ((0, -1, 1),), ((1, 0, np.nan),), ((0, 0, 0),)])
def test_bad_profiles(profile):
    with pytest.raises(ValueError, match='vibrato_profile'):
        Violin(vibrato_profile=profile)
