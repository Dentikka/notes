from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import Note, SingleCoilGuitar, Song, Track, cat
from notes.engine import RenderContext, Voice, render_score
from notes.engine.coil import OPEN
from notes.engine.electric_launch import differential, pressure
from notes.ir import Score


def pluck(guitar, rate=22050, string=3, fret=3, dur=0.21, seed=12, **params):
    midi = OPEN[string - 1] + fret
    v = Voice(440.0 * np.exp2((midi - 69) / 12.0), midi, dur, 0.75, dict(string=string, **params))
    return guitar.voice_with_lead(v, RenderContext(rate, 60), np.random.default_rng(seed))


@pytest.mark.parametrize("rate", [8000, 44100, 48000, 96000])
@pytest.mark.parametrize("length", [0.008, 0.04])
def test_focused_pick_preserves_release(rate, length):
    base = SingleCoilGuitar.dual_pick(pick_lead=length)
    assert "pick_focus" not in base.to_spec()
    focused = replace(base, pick_focus=1.0)
    a, body = pluck(base, rate)
    b, same = pluck(focused, rate)
    np.testing.assert_array_equal(body, same)
    assert a.shape == b.shape and b[0] == b[-1] == 0
    early = slice(None, -round(0.004 * rate))
    assert 0 < np.linalg.norm(b[early]) < 0.28 * np.linalg.norm(a[early])
    assert np.linalg.norm(b[-rate//1000:]) > 0.6 * np.linalg.norm(a[-rate//1000:])
    for opts in (dict(legato=True), dict(contact=0.0), dict(pick_lead=0.0)):
        assert pluck(focused, rate, **opts)[0] is None


def test_pick_focus_bounds_and_replay():
    for value in (True, np.nan, -0.5, 1.1):
        with pytest.raises(ValueError, match="pick_focus"):
            SingleCoilGuitar.dual_pick(pick_focus=value)
    with pytest.raises(ValueError, match="pick_focus"):
        SingleCoilGuitar.flex_pick(pick_focus=1.0)
    source = SingleCoilGuitar.dual_pick(amplified=False)
    phrase = cat(Note(52, .25), Note(57, .25))
    scores = [Song(Track("lead", replace(source, pick_focus=f))(phrase), seed=12, sample_rate=16000).compile()
              for f in (0., .8)]
    assert scores[0].events == scores[1].events
    x, y = [render_score(s).audio for s in scores]
    assert x.shape == y.shape and not np.array_equal(x, y)
    np.testing.assert_array_equal(y, render_score(Score.from_json(scores[1].to_json())).audio)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_wire_response(wide, rate):
    base = SingleCoilGuitar.flex_pick(wide=wide)
    assert "wire_response" not in base.to_spec()
    model = replace(base, wire_response=1.)
    for string in (1, 4, 6):
        _, y = pluck(model, rate, string)
        assert np.isfinite(y).all() and np.any(y)
        assert not np.array_equal(y, pluck(base, rate, string)[1])
        np.testing.assert_array_equal(y, pluck(model, rate, string)[1])
    score = Song(Track("lead", model)(Note(56, .3)), bpm=110, sample_rate=rate).compile()
    clone = Score.from_json(score.to_json())
    assert clone.tracks[0].instrument["wire_response"] == 1.
    np.testing.assert_array_equal(render_score(score).audio, render_score(clone).audio)


def test_wire_bounds():
    for bad in (True, -1., 1.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="wire_response"):
            SingleCoilGuitar.flex_pick(wire_response=bad)
    with pytest.raises(ValueError, match="wire_response"):
        SingleCoilGuitar(wire_response=.2)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("string", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("fret", [0, 12, 20])
def test_control_tapers_and_fundamental(wide, string, fret):
    h = np.arange(1.0, 57.0)
    r = 2 ** (fret / 12)
    f = 440.0 * np.exp2((OPEN[string - 1] + fret - 69) / 12.0)
    levels = pressure(h, string - 1, r, f, wide)
    phase = differential(h, string - 1, r, f, wide)
    for k in (*levels, *phase):
        assert np.isfinite(k).all()
        assert np.all(k[15:] == 0.0)
    assert all(k[0] == 0.0 for k in phase)
    assert np.max(abs(phase[1])) < 30.0


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000])
def test_lead_cannot_retime_the_score_or_change_the_string(wide, rate):
    g = SingleCoilGuitar.flex_pick(wide=wide, amplified=False)
    lead, body = pluck(g, rate, slide=-1.0)
    assert len(lead) == round(0.04 * rate) and lead[0] == lead[-1] == 0.0
    assert 0.0 < np.linalg.norm(lead) < np.linalg.norm(body)
    assert np.isfinite(lead).all() and np.isfinite(body).all()
    for cfg in ({"pick_lead": 0.0}, {"pick_lead": 0.008}):
        z, v = pluck(g, rate, **cfg, slide=-1.0)
        assert z is None if cfg["pick_lead"] == 0.0 else len(z) == round(0.008 * rate)
        np.testing.assert_array_equal(body, v)
    for param in (dict(legato=True), dict(palm_mute=True), dict(contact=0.0)):
        assert pluck(g, rate, **param)[0] is None
    other = replace(g, pick_model="fixed")
    assert not np.array_equal(pluck(other, rate)[1], pluck(g, rate)[1])
    np.testing.assert_array_equal(pluck(other, rate, palm_mute=True)[1], pluck(g, rate, palm_mute=True)[1])


@pytest.mark.parametrize("bad", [True, -0.01, 0.041, np.inf, np.nan])
def test_preparation_range(bad):
    with pytest.raises(ValueError, match="pick_lead"):
        SingleCoilGuitar.flex_pick(pick_lead=bad)
    with pytest.raises(ValueError, match="pick_lead"):
        pluck(SingleCoilGuitar.flex_pick(), pick_lead=bad)


def test_model_validity_and_legacy_serialization():
    with pytest.raises(ValueError, match="pick_model"):
        SingleCoilGuitar.round_pick(pick_model="bad")
    for factory in (SingleCoilGuitar, SingleCoilGuitar.nickel_neck, SingleCoilGuitar.flatwound):
        with pytest.raises(ValueError, match="round or wide"):
            factory(pick_model="flex")
    for factory in (SingleCoilGuitar, SingleCoilGuitar.round_pick, SingleCoilGuitar.wide_pick):
        spec = factory().to_spec()
        assert "pick_model" not in spec and "pick_lead" not in spec
        assert pluck(factory())[0] is None
    with pytest.raises(ValueError, match="pick_lead"):
        pluck(SingleCoilGuitar.flex_pick(pick_lead=0.01), pick_lead=0.02)


def test_audible_lead_and_ir_replay():
    g = SingleCoilGuitar.flex_pick(amplified=False, sympathetic_model="extended", sympathetic=0.2)
    melody = cat(Note(54, 0.24, 0.64).param(string=4), Note(57, 0.35, 0.72).param(string=4)).shift(0.25)
    score = Song(Track("lead", g)(melody), bpm=60, seed=193, sample_rate=16000).compile()
    assert float(score.events[0].time) == 0.25
    a = render_score(score).audio
    assert np.any(a[:, 3500:4000]) and not np.any(a[:, :3300])
    np.testing.assert_array_equal(a, render_score(Score.from_json(score.to_json())).audio)


def test_contact_meter_uses_one_clock_and_independent_levels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import pick_contact_audit as audit

    di = np.repeat([0.] * 10 + [.06, .08, .11, .13] + [1.] * 140, audit.MS)
    mic = np.pad(di, (audit.MS, 0)) * .2
    result = audit.measure(di, mic)
    assert [result[f"rise_{p}_ms"] for p in (5, 7, 10)] == [4, 3, 2]
    np.testing.assert_allclose(result["di_after_db"], 0., atol=1e-10)
    assert result["mic_after_db"][0] == pytest.approx(20 * np.log10(.13))
    np.testing.assert_allclose(result["mic_after_db"][1:], 0., atol=1e-10)
    with pytest.raises(ValueError):
        audit.measure(di, np.zeros_like(mic))
    with pytest.raises(ValueError):
        audit.measure(di[14 * audit.MS:], mic)


def test_comparison_keeps_previous_source_identical(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import electric_launch_audit as audit

    for wide in (False, True):
        variants = audit.sources(48, wide, 131)
        expected = audit.ta.sources([48], wide, 131)["extended"][0]
        np.testing.assert_array_equal(variants["fixed"], expected)
        assert np.any(variants["flex"][: audit.PRE])
        assert not np.any(variants["modes"][: audit.PRE])
        np.testing.assert_allclose(variants["modes"][4050:], variants["flex"][4050:], atol=1.0e-10)
