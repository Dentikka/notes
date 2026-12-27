from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Song, SteelGuitar, Track
from notes.ears import pluck_motion
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.steel_motion import finite_pluck, pitch_offset
from notes.ir import Score

BASE = SteelGuitar(attack="prepared")
NEW = SteelGuitar.responsive()


def render(inst, vel=0.9, **params):
    v = Voice(440.0, 69, 0.71, vel, {"string": 2, **params})
    return inst.voice_with_lead(v, RenderContext(22050, 60.0), np.random.default_rng(411))


def test_identity_and_independent_controls():
    assert not {"pluck_model", "tension", "loss_amount"}.intersection(BASE.to_spec())
    back = SteelGuitar.responsive(pluck_model="legacy", tension=0.0, loss_amount=0.0, pick_position=0.185)
    for x, y in zip(render(BASE), render(back), strict=True):
        np.testing.assert_array_equal(x, y)
    assert build_instrument(NEW.to_spec()) == NEW
    for name in ("tension", "loss_amount"):
        a = render(NEW, **{name: 0.0})[1]
        b = render(replace(NEW, **{name: 0.0}))[1]
        np.testing.assert_array_equal(a, b)
        assert np.std(a - render(NEW)[1]) > 1.0e-6
    # A left-hand note must not fire a second pick release.
    a = render(NEW, legato=True)
    b = render(NEW, legato=True, tension=0.0)
    assert a[0] is None
    np.testing.assert_array_equal(a[1], b[1])
    assert not np.any(render(NEW, vel=0.0)[1])


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
def test_detect_relaxation_in_detuned_synthetic_tone(rate):
    t = np.arange(rate * 2) / rate
    f = 486.0
    clock = np.cumsum(f * np.exp2(pitch_offset(t, 1, 0.9) / 12.0)) / rate
    x = np.cos(2 * np.pi * clock) + 0.42 * np.sin(4 * np.pi * clock) + 0.25 * np.cos(6 * np.pi * clock)
    obs = pluck_motion(x, rate, 71)
    assert obs.attack_cents_for(2, 0.9) == pytest.approx(6.31, abs=0.1)
    assert obs.tension_for(2, 0.9) == pytest.approx(1.0, abs=0.03)
    assert 5.0 < obs.cents[0] < 6.0 and obs.cents[5] == 0.0 and obs.cents[9] < -1.0
    assert min(obs.partial_counts) >= 3
    scaled = pluck_motion(np.stack([x * 0.13, x * 0.21]), rate, 71)
    np.testing.assert_allclose(scaled.cents, obs.cents, atol=0.00001)
    short = pluck_motion(x[: rate // 2], rate, 71)
    assert short.cents[-1] is None and not short.partial_counts[-1]


def test_constant_pitch_repeated_motion_and_short_tail():
    t = np.arange(48000) / 48000.0
    x = np.cos(2 * np.pi * 440 * t)
    a = pluck_motion(x, 48000, 69)
    assert a.tension_for(2, 0.8) is None
    assert a.attack_cents_for(2, 0.8) is None
    assert a.tension_for(1, 0.35) is None
    with pytest.raises(ValueError):
        a.tension_for(7, 0.5)
    with pytest.raises(ValueError):
        a.tension_for(1, np.nan)
    with pytest.raises(ValueError):
        pluck_motion(x * 0.0, 48000, 69)
    with pytest.raises(ValueError):
        pluck_motion(x[:800], 48000, 69)
    with pytest.raises(ValueError):
        pluck_motion(x, 48000, 36)
    with pytest.raises(ValueError):
        pluck_motion(x, 48000, 69, a4=0.0)
    with pytest.raises(ValueError):
        pluck_motion(np.full_like(x, np.nan), 48000, 69)
    with pytest.raises(ValueError):
        pluck_motion(x[:, None], 48000, 69)
    with pytest.raises(ValueError):
        pluck_motion(x, True, 69)


def test_picking_geometry_is_finite_and_pitch_relaxes():
    for wire in range(6):
        for velocity in (0.0, 0.35, 0.61, 0.89, 1.0):
            a = pitch_offset(np.linspace(0.0, 8.0, 501), wire, velocity)
            assert np.all(np.diff(a) <= 0.0) and a.max() < 0.12 and a[-1] < 1.0e-6
            for fret in (0.0, 8.0, 20.0):
                _, db = finite_pluck(np.arange(1.0, 81.0), wire, fret, 0.25, velocity, 0.0)
                assert np.isfinite(db).all() and db.min() > -30.0
    assert render(NEW, vel=0.7, slide=-2.0, bend=1.0, vibrato=0.05)[1].shape == render(BASE)[1].shape


def test_controls_preserve_score_and_ring():
    music = Note(69, 0.38, 0.9).param(string=2, tension=0.8) | Note(52, 0.48, 0.68).param(string=4, loss_amount=0.2)
    s = Song(Track("test", NEW)(music), bpm=110, sample_rate=22050, loudness=None).compile()
    a = render_score(s, workers=1)
    b = render_score(Score.from_json(s.to_json()), workers=1)
    np.testing.assert_array_equal(a.audio, b.audio)
    assert np.isfinite(a.audio).all() and a.audio.any()


@pytest.mark.parametrize("key", ["loss_amount", "tension"])
@pytest.mark.parametrize("value", [True, None, "1", -1.0, np.inf, np.nan, 2.1])
def test_invalid_controls(key, value):
    with pytest.raises(ValueError, match=key):
        replace(BASE, **{key: value})
    with pytest.raises(ValueError, match=key):
        render(NEW, **{key: value})


def test_invalid_pluck():
    with pytest.raises(ValueError, match="pluck_model"):
        SteelGuitar(pluck_model="bad")


def test_attack_fit_never_changes_the_slow_component():
    t = np.array([0.0, 0.03, 0.3, 1.6])
    a = pitch_offset(t, 1, 0.9, attack_cents=5.0)
    b = pitch_offset(t, 1, 0.9, attack_cents=0.0)
    assert a[0] - b[0] == pytest.approx(0.05)
    assert a[-1] == pytest.approx(b[-1], abs=1.0e-8)
    np.testing.assert_array_equal(render(NEW, attack_cents=6.31)[1], render(NEW)[1])
    with pytest.raises(ValueError, match="attack_cents"):
        render(BASE, attack_cents=2.0)
    for bad in (True, np.inf, -1.0, 12.01):
        with pytest.raises(ValueError, match="attack_cents"):
            render(NEW, attack_cents=bad)


@pytest.mark.parametrize("rate", [8000, 22050, 48000])
def test_random_noise_cannot_drive_an_attack_estimate(rate):
    for pitch in (40, 64, 76, 84):
        x = np.random.default_rng(42).standard_normal(rate)
        with pytest.raises(ValueError, match="no pitch support"):
            pluck_motion(x, rate, pitch)
