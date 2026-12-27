import json
from dataclasses import replace

import numpy as np
import pytest

from notes import Note, PedalDrive, Score, SingleCoilGuitar, Song, Track, place
from notes.engine import RenderContext, Voice, build_effect, build_instrument, render_score
from notes.engine.coil import OPEN
from notes.engine.round_pick import motion


def pluck(g, key, wire, sr=24000, dur=0.42, seed=5, velocity=0.75, **params):
    v = Voice(440.0 * np.exp2((key - 69) / 12), key, dur, velocity, dict(string=wire, **params))
    return g.voice(v, RenderContext(sr, 100.0), np.random.default_rng(seed))


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize("factory", [SingleCoilGuitar.round_pick, SingleCoilGuitar.wide_pick])
def test_range_on_all_strings(sr, factory):
    source = factory()
    for i, base in enumerate(OPEN, 1):
        for fret in (0, 10, 20, 24):
            y = pluck(source, base + fret, i, sr=sr, dur=0.088)
            assert len(y) == round(0.088 * sr) + round(source.release * sr)
            assert np.isfinite(y).all() and abs(y).max() > 0.001
            assert y[0] == 0.0 and abs(y[-1]) < 1.0e-4
        assert not pluck(source, base, i, sr=sr, dur=0.06, velocity=0.0).any()


@pytest.mark.parametrize("factory", [SingleCoilGuitar.round_pick, SingleCoilGuitar.wide_pick])
def test_motion_preserves_fundamental_and_has_no_tail_extrapolation(factory):
    h = np.arange(1.0, 57.0)
    for r in (1.0, 1.15, 2.0, 4.0):
        for curve in motion(h, r, wide=factory == SingleCoilGuitar.wide_pick):
            assert curve[0] == 0.0 and not curve[14:].any()
    v = factory(amplified=False)
    y = pluck(v, 55, 4)
    np.testing.assert_array_equal(y, pluck(v, 55, 4))
    assert not np.array_equal(y, pluck(replace(v, harmonic_motion=0.0), 55, 4))
    assert not np.array_equal(y, pluck(v, 55, 4, seed=9))
    assert not np.array_equal(y, pluck(v, 55, 4, pick_position=0.09))
    assert not np.array_equal(y, pluck(v, 55, 4, pick_hardness=0.25))
    assert not np.array_equal(y, pluck(v, 55, 4, bend=2.0, bend_time=0.18))
    np.testing.assert_array_equal(pluck(v, 55, 4, legato=True), pluck(v, 55, 4, legato=True, contact=0.0))
    assert "harmonic_motion" not in SingleCoilGuitar().to_spec()


@pytest.mark.parametrize(
    "bad",
    [
        dict(harmonic_motion=np.inf),
        dict(harmonic_motion=-0.01),
        dict(harmonic_motion=1.2),
        dict(harmonic_motion=True),
        dict(pickup="bridge"),
        dict(fret_damping=1.0),
    ],
)
def test_invalid_round_controls(bad):
    with pytest.raises(ValueError):
        SingleCoilGuitar.round_pick(**bad)
    with pytest.raises(ValueError):
        SingleCoilGuitar(harmonic_motion=0.2)


@pytest.mark.parametrize("mode", ["normal", "turbo", "solo"])
def test_device_spec_and_stereo(mode):
    fx = PedalDrive.rodent(mode=mode)
    assert build_effect(json.loads(json.dumps(fx.to_spec()))) == fx
    assert fx.integrated
    if mode == "normal":
        assert fx == PedalDrive.rodent()
    else:
        assert fx != PedalDrive.rodent()
        with pytest.raises(ValueError):
            PedalDrive.rodent(0.4, 0.5, mode=mode)
        with pytest.raises(ValueError):
            PedalDrive.rodent(0.5, 0.4, mode=mode)
    for sr in (8000, 44100, 48000):
        ctx = RenderContext(sr, 114)
        x = np.sin(2.0 * np.pi * 330.0 * np.arange(sr // 8) / sr) * 0.18
        y = fx.process(np.stack([x, np.zeros_like(x)]), ctx)
        assert np.isfinite(y).all() and y.shape == (2, len(x))
        assert not y[1].any() and np.std(y[0]) > 0.01


def test_bad_switch():
    for value in (False, "other", None, []):
        with pytest.raises(ValueError):
            PedalDrive.rodent(mode=value)


@pytest.mark.parametrize("mode", ["normal", "turbo", "solo"])
def test_input_pad_is_applied_to_the_whole_pedal(mode):
    p = PedalDrive.rodent(mode=mode)
    assert "input_db" not in p.to_spec()
    ctx = RenderContext(44100, 90)
    x = 0.12 * np.sin(np.arange(24000) * 2.0 * np.pi * 247 / ctx.sr)
    y = replace(p, input_db=-23.0)
    np.testing.assert_array_equal(y.process(x, ctx), p.process(x * 10.0 ** (-23.0 / 20.0), ctx))
    assert build_effect(y.to_spec()) == y
    assert not np.allclose(replace(p, trim_db=p.trim_db - 23.0).process(x, ctx), y.process(x, ctx))
    for bad in (-61.0, 25.0, np.inf, True):
        with pytest.raises(ValueError):
            replace(p, input_db=bad)


@pytest.mark.parametrize("factory", [SingleCoilGuitar.round_pick, SingleCoilGuitar.wide_pick])
def test_guitar_roundtrip_and_palm_control(factory):
    v = factory(pick_return=1.0, drive_stage=PedalDrive.rodent(mode="turbo"))
    assert v == build_instrument(json.loads(json.dumps(v.to_spec())))
    assert v.inserts()[-2] == v.drive_stage
    a = Note(48, 0.92).param(string=5)
    b = Note(50, 1.0).param(string=5)
    c = Note(40, 0.3).param(string=6, palm_mute=True)
    s = Song(Track("g", v)(place([(0, a), (1, b), (2, c)])), sample_rate=24000, bpm=118).compile()
    y = render_score(s).audio
    assert np.isfinite(y).all() and np.max(abs(y)) > 0.01
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)
