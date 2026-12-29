from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from notes import Fader, Note, Score, SingleCoilGuitar, Song, Track
from notes.engine import RenderContext, build_effect, render_score
from notes.engine.loudness import lufs


def test_restore_dynamics_across_tempo_change_with_late_entry():
    ctx = RenderContext(16000, 120, offset=8000, tempo=((0, 120.), (3, 60.)))
    t = np.arange(32000)/ctx.sr
    wet = .1*np.sin(2*np.pi*220*t)[None, :]*np.array([[1.], [.4]])
    dry = wet*np.where(t < 1., .4, 1.)
    ride = Fader.restore_dynamics(dry, wet, ctx)
    restored = build_effect(ride.to_spec()).process(wet, ctx)
    assert lufs(restored, ctx.sr) == pytest.approx(lufs(wet, ctx.sr), abs=.01)
    assert np.std(restored[:, 18000:]) > 1.5*np.std(restored[:, :14000])
    np.testing.assert_allclose(restored[1], .4*restored[0])
    assert Fraction(ride.points[0][0]) == 1
    assert Fraction(ride.points[30][0]) == Fraction(7, 2)
    match = Fader.restore_dynamics(dry, wet, ctx, target_lufs=-26.)
    assert lufs(match.process(wet, ctx), ctx.sr) == pytest.approx(-26.)
    for bad in (wet*0., wet[:, :20], wet*np.nan):
        with pytest.raises(ValueError):
            Fader.restore_dynamics(dry, bad, ctx)


def test_gain_in_beats_across_tempo_change_and_buffer_boundaries():
    ctx = RenderContext(8000, 120, tempo=((Fraction(0), 120.0), (Fraction(2), 60.0)))
    effect = Fader(points=[(1, 0), (3, -12)])
    x = np.ones((2, 20000))
    y = effect.process(x, ctx)
    np.testing.assert_allclose(
        20 * np.log10(y[0, [0, 4000, 6000, 8000, 12000, 16000, 19999]]), [0, 0, -3, -6, -9, -12, -12], atol=1.0e-12
    )
    np.testing.assert_array_equal(y[0], y[1])
    np.testing.assert_array_equal(y[:, 7001:15500], effect.process(x[:, 7001:15500], replace(ctx, offset=7001)))
    np.testing.assert_array_equal(x, 1.0)
    assert Fader().process(x, ctx) is x


def test_gain_in_seconds_for_standalone_constant_tempo():
    ctx = RenderContext(12000, 100, offset=3600)
    fx = Fader(points=[(0, -12), ("3/2", 6)])
    assert fx == build_effect(fx.to_spec()) == Fader(points=((0, -12), (Fraction(3, 2), 6)))
    x = np.ones(12000)
    np.testing.assert_allclose(20 * np.log10(fx.process(x, ctx)[[0, 3600, 7200, 11999]]), [-6, 0, 6, 6])
    assert fx.process(x[:0], ctx).size == 0


def test_delayed_guitar_post_amp_ride_and_ir():
    def score(fx):
        guitar = SingleCoilGuitar.nickel_neck(amplified=False)
        track = Track("late", guitar, fx=fx)
        return Song(
            track(Note(57, 3.0).param(string=4).shift(2)),
            bpm=120,
            tempo=[(0, 120), (3, 60)],
            sample_rate=24000,
            loudness=None,
            seed=733,
        ).compile()

    f = Fader(points=[(1, -12), (5, 0)])
    s = score((f,))
    dry = render_score(score(())).audio
    result = render_score(s).audio
    assert np.max(abs(result)) > 0.0
    np.testing.assert_array_equal(result, render_score(Score.from_json(s.to_json())).audio)
    expected = f.process(dry[:, :84000], RenderContext(24000, 120, tempo=s.tempo))
    np.testing.assert_allclose(expected, result[:, :84000], atol=2.0e-8)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        True,
        [2],
        ["0"],
        [(0, 1, 2)],
        [(1, 0), (1, 3)],
        [(3, 0), (1, 2)],
        [(float("inf"), 0)],
        [(False, 0)],
        [(-1, 4)],
        [("1/0", 5)],
        [(0, True)],
        [(1, float("nan"))],
        [(2, -121)],
        [(2, 25)],
    ],
)
def test_bad_fader_points(bad):
    with pytest.raises(ValueError):
        Fader(points=bad)
