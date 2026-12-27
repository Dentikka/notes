"""Gate-dependent palm pressure must preserve timing and old recordings."""

from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Score, SingleCoilGuitar, Song, Track, place
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.coil import OPEN
from notes.engine.nickel import stop_loss

NECK = SingleCoilGuitar.nickel_neck(amplified=False)
GATED = replace(NECK, palm_timing="gate")


def wire(source, *, string=2, gate=0.26, sr=24000, muted=True, **kw):
    pitch = OPEN[string - 1] + 5
    v = Voice(440 * 2 ** ((pitch - 69) / 12), pitch, gate, 0.75, dict(string=string, palm_mute=muted, **kw))
    return source.voice(v, RenderContext(sr, 90), np.random.default_rng(814))


@pytest.mark.parametrize("rate", [8000, 22050, 44100, 48000, 96000])
def test_gates(rate):
    for string in range(1, 7):
        for gate in (0.001, 0.053, 0.18, 0.72, 1.1):
            y = wire(GATED, sr=rate, string=string, gate=gate)
            assert np.isfinite(y).all()
            assert len(y) == round(gate * rate) + round(0.06 * rate)
            assert np.max(abs(y)) < 1.2


def test_gate_response_and_independent_overrides():
    for g, other in [(NECK, GATED), (GATED, NECK)]:
        np.testing.assert_array_equal(wire(g, muted=False), wire(other, muted=False))
        np.testing.assert_array_equal(wire(g, palm_timing=other.palm_timing), wire(other))
        np.testing.assert_array_equal(wire(g, palm_close=0.128), wire(other, palm_close=0.128))
    assert "palm_timing" not in NECK.to_spec()
    assert build_instrument(NECK.to_spec()) == NECK
    assert build_instrument(GATED.to_spec()) == GATED
    assert not np.array_equal(wire(GATED), wire(NECK))
    assert not np.array_equal(wire(GATED), wire(GATED, mute_decay=0.37))
    assert np.linalg.norm(wire(GATED, gate=0.31)[4200:5100]) > 100 * np.linalg.norm(wire(GATED, gate=0.12)[4200:5100])
    assert np.linalg.norm(wire(GATED, palm_pressure=2.0)[4800:6000]) < np.linalg.norm(wire(GATED)[4800:6000])


def test_stop_curve_is_monotone_with_continuous_slope():
    x = np.arange(20001) / 10000
    y = stop_loss(x, 0.68, 100.0)
    assert np.all(y[:6801] == 0.0)
    assert np.all(np.diff(y) >= 0.0)
    assert np.max(abs(np.diff(y, n=2))) < 0.00001
    assert y[-1] == pytest.approx(125.0)


def test_tempo_change_and_ir_roundtrip():
    n = Note(64, 0.5, 0.75).param(string=2, palm_mute=True)
    performance = Track("guitar", GATED)(place([(0, n), (1, n), (2, n.param(palm_timing="fret"))]))
    s = Song(performance, tempo=[(0, 125), (0.25, 90), (1, 180)], seed=35, sample_rate=24000).compile()
    other = Score.from_json(s.to_json())
    assert s == other
    assert s.tempo_map().seconds(0.5) == pytest.approx(0.25 * 60 * (1 / 125 + 1 / 90))
    np.testing.assert_array_equal(render_score(s).audio, render_score(other).audio)


def test_invalid_timing_mode():
    with pytest.raises(ValueError, match="palm_timing"):
        SingleCoilGuitar(palm_timing="gate")
    with pytest.raises(ValueError, match="palm_timing"):
        replace(NECK, palm_timing="oops")
    with pytest.raises(ValueError, match="palm_timing"):
        wire(NECK, muted=False, palm_timing="gate")
    with pytest.raises(ValueError, match="palm_timing"):
        wire(NECK, palm_timing=3)
    with pytest.raises(ValueError, match="palm_timing"):
        wire(SingleCoilGuitar(), palm_timing="gate")
