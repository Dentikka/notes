from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Score, SingleCoilGuitar, Song, Track, place
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.coil import OPEN
from notes.engine.dual_pickup import modes


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000, 96000])
def test_dual_pickup_voice(rate):
    g = SingleCoilGuitar.dual_pick(amplified=False)
    ctx = RenderContext(rate, 100.0)
    assert build_instrument(g.to_spec()) == g
    for wire, k in enumerate(OPEN, 1):
        p = k + 9
        v = Voice(440.0 * 2 ** ((p - 69) / 12), p, 0.17, 0.75, dict(string=wire))

        def play(v=v):
            return g.voice(v, ctx, np.random.default_rng(42))

        y = play()
        assert np.isfinite(y).all() and np.any(y)
        np.testing.assert_array_equal(y, play())
        changed = replace(v, params=dict(string=wire, pick_position=0.09))
        assert not np.array_equal(y, play(changed))
        shifted = replace(g, pickup_position=.09)
        assert not np.array_equal(y, shifted.voice(v, ctx, np.random.default_rng(42)))


def test_dual_geometry_and_loss():
    for wire, key in enumerate(OPEN):
        for fret in (0, 5, 12, 17, 22):
            r = 2 ** (fret / 12)
            f = 440 * 2 ** ((key + fret - 69) / 12)
            g, s, lift, t = modes(wire, np.arange(1.0, 57.0), r, f, None, None, 0.0)
            assert np.linalg.norm(g) == pytest.approx(0.48)
            assert np.min(s) >= 2 and np.max(lift) <= 9 and t > 0
    with pytest.raises(ValueError):
        SingleCoilGuitar(pick_model="dual")
    with pytest.raises(ValueError):
        SingleCoilGuitar.dual_pick(wire_response=1.0)


def test_dual_string_link_and_serialization():
    g = SingleCoilGuitar.dual_pick(linked_stops=True, sympathetic_model="extended", sympathetic=0.6)
    part = place([(0, Note(57, 0.23, 0.7).param(string=3)), (0.24, Note(59, 0.19, 0.68).param(string=3, legato=True))])
    s = Song(Track("lead", g)(part), seed=25, bpm=60, sample_rate=24000).compile()
    y = render_score(s).audio
    assert np.isfinite(y).all() and np.any(y)
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)
