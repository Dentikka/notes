from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from notes import Song, SteelGuitar, Track, strum
from notes.engine import RenderContext, Voice, render_score
from notes.engine.steel_sweep import response
from notes.ir import Score

SHAPE = (None, 3, 2, None, 1, 0)


def chord(form=SHAPE, **options):
    phrase = strum(form, dur=1, vel=0.63, **options)
    return Song(Track("g", SteelGuitar.concert())(phrase), bpm=110, sample_rate=16000).compile()


def line(score):
    return sorted(score.events, key=lambda e: e.time)


def test_default_strum_preserves_timing_and_params():
    a = chord()
    b = chord(stroke="even", spread=Fraction(1, 16))
    assert a.to_json() == b.to_json()
    assert [e.time * 64 for e in line(a)] == [0, 1, 3, 4]
    assert all(dict(e.params) == dict(string=s) for e, s in zip(line(a), (5, 4, 2, 1), strict=True))


@pytest.mark.parametrize("stroke", ["brush", "quick"])
@pytest.mark.parametrize("direction", ["up", "down"])
def test_sweep_has_a_shared_end_and_respects_skipped_strings(stroke, direction):
    config = dict(spread=Fraction(1, 7), stroke=stroke, direction=direction)
    score = chord(**config)
    events = line(score)
    assert events[0].time == 0 and events[-1].time == Fraction(1, 7)
    assert all(e.end == 1 and e.vel == 0.63 for e in events)
    assert sum(e.param("source_gain_db") for e in events) == pytest.approx(0.0)
    assert all(e.param("strum_touch") == f"{stroke}_{direction}" for e in events)
    full = line(chord((None, 3, 2, 0, 1, 0), **config))
    assert [e.time for e in events] == [e.time for e in full if e.param("string") != 3]
    assert [e.param("string") for e in events] == ([5, 4, 2, 1] if direction == "down" else [1, 2, 4, 5])
    dt = np.diff([e.time for e in full])
    assert (dt[0] > dt[-1]) == (direction == "down")
    a = render_score(score).audio
    assert np.isfinite(a).all() and np.max(abs(a)) > 0.01
    np.testing.assert_array_equal(a, render_score(Score.from_json(score.to_json())).audio)


def test_default_speed_and_one_string():
    for direction in ["up", "down"]:
        assert (
            line(chord(stroke="quick", direction=direction))[-1].time
            < line(chord(stroke="brush", direction=direction))[-1].time
        )
    options = (None, None, None, 0, None, None)
    assert line(chord(options, stroke="quick")) == line(chord(options))
    with pytest.raises(ValueError, match="stroke"):
        chord(stroke="other")
    with pytest.raises(ValueError, match="strum_touch"):
        response(np.zeros(50), 44100, "other")


def test_response_commutes_with_gate_length_before_note_off():
    model = SteelGuitar.concert()
    ctx = RenderContext(16000, 100)
    for touch in ("brush_down", "brush_up", "quick_down", "quick_up"):

        def pick(duration, params):
            v = Voice(110.0, 45, duration, 0.63, dict(string=5, **params))
            return model.voice(v, ctx, np.random.default_rng(411))

        full = pick(1.0, {})
        onset = pick(0.7, dict(strum_touch=touch))
        np.testing.assert_array_equal(response(full, ctx.sr, touch)[:9600], onset[:9600])


def test_candidate_grips_and_signal_validation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import strum_audit as tool

    for root, s in enumerate(tool.names):
        for suffix, third in [("", 4), ("m", 3)]:
            candidates = list(tool.grips(s + suffix))
            assert candidates
            for frets, pitches in candidates:
                assert len(frets) == 6 and set((pitches - root) % 12) == {0, third, 7}
    with pytest.raises(ValueError, match="duplicate"):
        tool.evaluate([dict(sha256="a")] * 2, "fit", 981, 1)
    with pytest.raises(ValueError, match="short"):
        tool.analyse(np.zeros(200))
