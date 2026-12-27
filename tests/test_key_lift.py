from dataclasses import replace

import numpy as np
import pytest

from notes import Note, Piano, Song, Track
from notes.engine import RenderContext, Voice, build_instrument
from notes.engine.dampers import damper_motions, graded_curves
from notes.engine.key_return import LENGTH, key_noise
from notes.engine.mixer import _render_track
from notes.ir import Score

SR = 16000
CTX = RenderContext(SR, 60.0)
BASE = Piano.grand(register_model="balanced", sustain=0.7)
MODEL = replace(BASE, damper_model="graded")
V = Voice(220.0, 57, 0.103, 0.64, {})


def play(p=MODEL, v=V):
    return p.voice(v, CTX, np.random.default_rng(413))


def test_legacy_and_full_lift():
    assert "key_return" not in BASE.to_spec() and "repeat_lift" not in BASE.to_spec()
    np.testing.assert_array_equal(play(BASE), play(replace(BASE, key_return=0.0, repeat_lift=False)))
    for v in (
        replace(V, damper_motion=((0.0, 1.0),)),
        replace(V, pitch=93, freq=1760.0),
        replace(V, params={"pedal": True}),
    ):
        np.testing.assert_array_equal(play(BASE, v), play(MODEL, v))
    assert np.max(abs(play(MODEL) - play(BASE))) > 1.0e-6
    np.testing.assert_array_equal(play(BASE)[: CTX.samples(V.dur)], play()[: CTX.samples(V.dur)])


@pytest.mark.parametrize("pitch", [25, 42, 60, 78, 87])
def test_gains_passive_different_and_frozen(pitch):
    curves = graded_curves(((0.0, 0.0), (0.154, 1.0), (0.317, 0.4)), pitch, SR, 0.7, 0.18)
    dry = graded_curves((), pitch, SR, 0.7, 0.18)
    for y, z in zip(curves, dry, strict=True):
        assert y[0] == 1.0 and y.min() > 0 and np.max(np.diff(y)) <= 1.0e-13
        plateau = y[CTX.samples(0.154) : CTX.samples(0.317)]
        assert np.ptp(plateau) == 0.0 and 0.0 < plateau[0] < 1.0
        np.testing.assert_array_equal(y[: CTX.samples(0.154)], z[: CTX.samples(0.154)])
        assert y[-1] > z[-1]
    assert np.max(abs(curves[0] - curves[1])) > 0.01


@pytest.mark.parametrize("duration", [0.0001, 0.013, 0.205])
def test_direct_matches_block_at_any_gate(duration):
    v = replace(V, dur=duration)
    np.testing.assert_allclose(play(MODEL, v), play(replace(MODEL, ring_method="direct"), v), rtol=1.0e-7, atol=2.0e-11)


def test_return_occurs_at_key_up_not_pedal_up_and_can_be_silenced():
    p = replace(MODEL, key_return=1.0)
    v = replace(V, damper_motion=((0.0, 1.0), (0.51, 0.0)))
    dry = play(MODEL, v)
    wet = play(p, v)
    np.testing.assert_array_equal(wet, play(MODEL, replace(v, params={"key_return": 1.0})))
    np.testing.assert_array_equal(dry, play(p, replace(v, params={"key_return": 0.0})))
    np.testing.assert_array_equal(wet, play(p, v))
    gate = CTX.samples(V.dur)
    diff = wet - dry
    assert not np.any(diff[:gate]) and not np.any(diff[gate + CTX.samples(LENGTH) :])
    assert np.std(diff[gate : gate + CTX.samples(0.18)]) > 1.0e-5
    assert not np.any(play(p, replace(V, vel=0.0)))
    assert not np.any(play(replace(p, level=0.0)))
    assert not np.any(key_noise(54, 0.0, SR, np.random.default_rng(2)))
    assert replace(p, sustain=0.2).release_time_for({}) == LENGTH


def test_repeats_reopen_only_the_same_key_with_real_tempo():
    phrase = Note(57, 0.25) | Note(57, 0.6).shift(0.375) | Note(56, 0.25).shift(0.265)

    def score(p):
        return Song(Track("p", p)(phrase), tempo=[(0, 60), (0.5, 120)], sample_rate=SR, loudness=None).compile()

    s = score(replace(MODEL, repeat_lift=True, key_return=0.8))
    assert not damper_motions(s.events, (), s.tempo_map(), 0.7)
    motions = damper_motions(s.events, (), s.tempo_map(), 0.7, reopen=True)
    assert set(motions) == {0}
    np.testing.assert_allclose(motions[0], ((0.0, 0.0), (0.125, 1.0), (0.4875, 0.0)), atol=1e-14)
    assert build_instrument(s.track("p").instrument) == replace(MODEL, repeat_lift=True, key_return=0.8)
    np.testing.assert_array_equal(_render_track(s, "p")[1], _render_track(Score.from_json(s.to_json()), "p")[1])
    x = _render_track(score(MODEL), "p")[1]
    y = _render_track(score(replace(MODEL, repeat_lift=True)), "p")[1]
    np.testing.assert_array_equal(x[:, :6000], y[:, :6000])
    assert np.std(x - y) > 1.0e-6


def test_repeated_key_and_pedal_share_the_lift():
    # The second hold starts at release and the pedal takes over before it ends.
    phrase = Note(57, 0.25) | Note(57, 0.25).shift(0.25)
    score = Song(Track("p", MODEL)(phrase), bpm=60).compile()
    m = damper_motions(score.events, [(0.375, 0.5), (0.625, 0.0)], score.tempo_map(), 0.7, reopen=True)
    assert m[0] == ((0.0, 1.0), (0.25, 0.5), (0.375, 0.0))


@pytest.mark.parametrize("value", [True, False, None, "1", -1, 4, np.nan, np.inf])
def test_invalid_key_return(value):
    with pytest.raises(ValueError, match="key_return"):
        replace(MODEL, key_return=value)
    with pytest.raises(ValueError, match="key_return"):
        play(MODEL, replace(V, params={"key_return": value}))


def test_invalid_controls():
    with pytest.raises(ValueError, match="hammer"):
        Piano(damper_model="graded")
    with pytest.raises(ValueError, match="repeat_lift"):
        replace(BASE, repeat_lift=1)
    with pytest.raises(ValueError, match="motion"):
        graded_curves(((0.4, 1.0),), 54, SR, 0.8, 0.2)
