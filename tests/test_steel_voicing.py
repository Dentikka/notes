from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import Note, Song, SteelGuitar, Track, cat
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.coil import OPEN
from notes.engine.steel_voice import body_losses, coupling_clocks, voicing
from notes.ir import Score


def pluck(guitar, key, wire, sr, velocity, **params):
    v = Voice(440.0 * np.exp2((key - 69) / 12.0), key, 0.29, velocity, dict(string=wire, **params))
    return guitar.voice_with_lead(v, RenderContext(sr, 90), np.random.default_rng(413))


@pytest.mark.parametrize("rate", [16000, 24000, 44100, 48000])
def test_pick_edge_is_local_to_release(rate):
    base = SteelGuitar.concert()
    assert 'pick_edge' not in base.to_spec()
    edge = replace(base, pick_edge=1.)
    assert build_instrument(edge.to_spec()) == edge
    for key, wire in [(43, 6), (50, 5), (53, 4), (59, 3), (62, 2), (69, 1)]:
        before, x = pluck(base, key, wire, rate, .9)
        after, y = pluck(edge, key, wire, rate, .9)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(x, pluck(edge, key, wire, rate, .9, pick_edge=0.)[1])
        assert np.isfinite(y).all() and np.any(x != y)
        z = pluck(base, key, wire, rate, .9, pick_edge=(1., 0.))[1]
        assert np.array_equal(x, z) == (wire <= 3)
        np.testing.assert_array_equal(x[round(.26*rate):], z[round(.26*rate):])
        np.testing.assert_array_equal(pluck(base, key, wire, rate, .9, legato=True)[1],
                                      pluck(edge, key, wire, rate, .9, legato=True)[1])


def test_pick_edge_validation_and_ir():
    with pytest.raises(ValueError, match="pick_edge"):
        SteelGuitar(pick_edge=1.)
    for bad in (True, np.nan, -.1, 1.01, (0.,), (.9, False)):
        with pytest.raises(ValueError, match="pick_edge"):
            SteelGuitar.concert(pick_edge=bad)
        with pytest.raises(ValueError, match="pick_edge"):
            pluck(SteelGuitar.concert(), 50, 5, 24000, .8, pick_edge=bad)
    inst = SteelGuitar.concert(pick_edge=(.4, .9))
    line = cat(Note(43, .23), Note(67, .39).param(pick_edge=(.5, 1.)))
    s = Song(Track('acoustic', inst)(line), bpm=60, sample_rate=24000).compile()
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)


def test_body_loss_is_local_and_nonnegative():
    hz = np.array([82., 103.58, 140., 183.43, 207.91, 310., 440.])
    prompt, slow = body_losses(hz)
    assert prompt[1] > 60 and prompt[3] > 45 and slow[4] > 4
    assert prompt[2] < 1 and np.all(prompt[-2:] == 0) and np.all(slow[-2:] == 0)
    for sustain in (.1, 1., 5.):
        t = np.arange(6001) / 1000.
        a, b = coupling_clocks(t, sustain)
        assert np.all(a[t < .07*sustain] == 0) and np.all(b[t < .07*sustain] == 0)
        assert np.all(np.diff(a) >= -1.e-12) and np.all(np.diff(b) >= 0)
        assert np.max(a) <= .4


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_body_coupling_keeps_preparation_attack_and_high_notes(rate):
    base = SteelGuitar.concert()
    coupled = replace(base, body_coupling=1.)
    assert "body_coupling" not in base.to_spec()
    assert build_instrument(coupled.to_spec()) == coupled
    for key, wire in ((42, 6), (54, 4), (64, 1)):
        p, a = pluck(base, key, wire, rate, .63)
        q, b = pluck(coupled, key, wire, rate, .63)
        np.testing.assert_array_equal(p, q)
        np.testing.assert_array_equal(a[:int(.07*rate)], b[:int(.07*rate)])
        assert np.isfinite(b).all() and len(a) == len(b)
        assert np.array_equal(a,b) == (key == 64)


def test_body_coupling_rejects_bad_settings():
    with pytest.raises(ValueError, match="body_coupling"):
        SteelGuitar(body_coupling=1.)
    for value in (True, -.1, 1.1, np.inf, (1.,), (0., 1., np.nan)):
        with pytest.raises(ValueError, match="body_coupling"):
            SteelGuitar.concert(body_coupling=value)


def test_body_modes_are_independent():
    f = np.array([103.58, 183.43, 207.91])
    modes = [body_losses(f, row) for row in np.eye(3)]
    np.testing.assert_allclose(np.sum(modes, axis=0), body_losses(f))
    assert not modes[0][1].any() and not modes[1][1].any() and not modes[2][0].any()
    model = SteelGuitar.concert(body_coupling=[0., .7, .8])
    assert build_instrument(model.to_spec()) == model
    assert SteelGuitar.concert(body_coupling=1.) == SteelGuitar.concert(body_coupling=(1., 1., 1.))


def test_identity_and_struck_string_roundtrip():
    old = SteelGuitar.responsive()
    assert "body_model" not in old.to_spec()
    new = SteelGuitar.concert()
    assert build_instrument(new.to_spec()) == new
    assert replace(new, body_model="standard") == old
    with pytest.raises(ValueError, match="body_model"):
        replace(new, body_model="unknown")
    line = cat(Note(45, 0.5, 0.5).param(string=5), Note(47, 0.5, 0.73).param(string=5, legato=True))
    s = Song(Track("steel", new)(line), bpm=95, sample_rate=16000).compile()
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
@pytest.mark.parametrize("wire", [1, 2, 3, 4, 5, 6])
def test_control_tapers_and_velocity(rate, wire):
    guitar = SteelGuitar.concert()
    key = OPEN[wire - 1] + 12
    x = pluck(guitar, key, wire, rate, 0.64)
    assert np.isfinite(x[1]).all() and np.max(abs(x[1])) > 1.0e-4
    np.testing.assert_array_equal(x[1], pluck(guitar, key, wire, rate, 0.64)[1])
    assert not np.array_equal(x[1], pluck(SteelGuitar.responsive(), key, wire, rate, 0.64)[1])
    assert not pluck(guitar, key, wire, rate, 0.0)[1].any()
    assert pluck(guitar, key, wire, rate, 0.6, legato=True)[0] is None
    h = np.arange(1.0, 81.0)
    controls = voicing(h, wire - 1, 12, 440.0 * 2 ** ((key - 69) / 12.0), 0.66)
    for c in controls:
        assert np.isfinite(c).all() and not c[29:].any()


def test_reference_windows_match_and_late_missing_is_explicit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import steel_voicing_audit as tool

    x = np.sin(2 * np.pi * 110.0 * np.arange(96000) / 48000.0)
    z = tool.describe(x, 45, 5)
    err = tool.error(z, z)
    assert err["pressure"] == 0.0 and err["decay"] == 0.0 and err["envelope"][-1] is None
    assert tool.error(tool.describe(x[:72000], 45, 5), z)["tail"] is None
