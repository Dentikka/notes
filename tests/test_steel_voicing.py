from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import Note, Song, SteelGuitar, Track, cat
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.coil import OPEN
from notes.engine.steel_voice import voicing
from notes.ir import Score


def pluck(guitar, key, wire, sr, velocity, **params):
    v = Voice(440.0 * np.exp2((key - 69) / 12.0), key, 0.29, velocity, dict(string=wire, **params))
    return guitar.voice_with_lead(v, RenderContext(sr, 90), np.random.default_rng(413))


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
