"""Two synthetic stereo sends retain the scored attack and mix position."""

from dataclasses import replace

import numpy as np
import pytest
from notes import Note, RockKit, Score, Song, Track, place
from notes.engine import RenderContext, Voice, render_score
from notes.engine.mixer import _render_track
from notes.engine.shell_mics import ROUTES, paths, returns
from notes.ir.gm import GM_DRUMS

KIT = RockKit(shell_model="studio")
PAIR = replace(KIT, shell_overheads=0.45, shell_ambience=0.29)


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize("sound", list(ROUTES))
def test_positions(rate, sound):
    for room in [False, True]:
        kernel = paths(sound, rate, room)
        assert not kernel.flags.writeable
        assert np.isfinite(kernel).all()
        assert not np.array_equal(kernel[0], kernel[1])
        impulse = np.zeros(120)
        impulse[0] = 1.0
        wet = returns(impulse, rate, sound, float(not room), float(room))
        for j in range(2):
            start = round(ROUTES[sound][j + 2 * int(room)][0] * 0.001 * rate)
            assert not wet[j, :start].any()
            assert np.max(abs(wet[j, start : start + round(0.002 * rate)])) > 0.0005
        np.testing.assert_allclose(wet[:, : kernel.shape[1]], kernel, atol=1.0e-12)
    assert returns(impulse, rate, sound, 0.0, 0.0) is None
    assert not returns(np.zeros(540), rate, sound, 0.2, 0.3).any()


def hit(name, velocity=0.73, **kw):
    return Note(GM_DRUMS[name], 0.12, velocity).param(sound=name, **kw)


def render(model=PAIR, when=0.0, pan=0.0, name="tom_mid", **params):
    track = Track("kit", model, pan=pan)(place([(when, hit(name, **params))]))
    s = Song(track, bpm=60, seed=711, sample_rate=24000, loudness=None).compile()
    return _render_track(s, "kit")


def test_dry_matches_close_and_gains_are_linear():
    assert "shell_overheads" not in KIT.to_spec() and "shell_ambience" not in KIT.to_spec()
    ctx = RenderContext(24000, 60.0)
    v = Voice(0.0, 41, 0.2, 0.8, {})
    np.testing.assert_array_equal(
        KIT.voice(v, ctx, np.random.default_rng(42)), PAIR.voice(v, ctx, np.random.default_rng(42))
    )
    _, dry, _ = render(KIT)
    _, combined, _ = render()
    _, over, _ = render(replace(PAIR, shell_ambience=0.0))
    _, far, _ = render(replace(PAIR, shell_overheads=0.0))
    np.testing.assert_allclose(over + far - dry, combined, atol=2.0e-7)
    np.testing.assert_array_equal(dry[:, :48], combined[:, :48])
    assert np.std((combined - dry)[:, 180:]) > 1.0e-4
    _, half, _ = render(source_gain_db=-6.0)
    np.testing.assert_allclose(half, combined * 10 ** (-6.0 / 20.0), atol=2.0e-7)
    _, panned, _ = render(pan=1.0)
    # The dry pan law leaves cos(pi/2) floating-point residue on the left.
    np.testing.assert_array_equal(panned[0],render(KIT,pan=1.)[1][0])
    assert np.max(abs(panned[0])) < 1.e-14
    assert panned[1].any()


def test_only_shells_and_short_decay():
    np.testing.assert_array_equal(render(KIT, name="snare")[1], render(PAIR, name="snare")[1])
    offset, y, _ = render(when=0.8, decay=0.04)
    assert offset == 19200 and y.shape[1] >= round(0.68 * 24000)
    assert np.std(y[:, 6000:9000]) > 1.0e-7
    assert not render(velocity=0.0)[1].any()


def test_score_preserves_delays_and_pan():
    part = Track("kit", PAIR, pan=-0.16)(place([(0.0, hit("kick")), (0.38, hit("tom_floor", hit_position=0.57))]))
    s = Song(part, bpm=105, sample_rate=16000, seed=71, loudness=None).compile()
    copy = Score.from_json(s.to_json())
    assert s == copy
    np.testing.assert_array_equal(render_score(copy).audio, render_score(s).audio)


@pytest.mark.parametrize("control", ["shell_overheads", "shell_ambience"])
@pytest.mark.parametrize("value", [-0.1, 1.1, np.inf, np.nan, None, True])
def test_bad_gain(control, value):
    with pytest.raises(ValueError, match=control):
        replace(KIT, **{control: value})
