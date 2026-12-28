from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Score, Song, SteelGuitar, Track, place
from notes.engine import build_instrument
from notes.engine.mixer import _render_track
from notes.engine.steel_stereo import steel_side


def test_stereo_control_and_spec():
    base = SteelGuitar.concert()
    assert "stereo_width" not in base.to_spec()
    wide = replace(base, stereo_width=-2.5)
    assert build_instrument(wide.to_spec()) == wide
    for bad in (True, np.inf, np.nan, 3.01, -3.01):
        with pytest.raises(ValueError, match="stereo_width"):
            replace(base, stereo_width=bad)


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 44100, 48000, 96000])
def test_reflection_arrival_and_frequency_response(rate):
    x = np.zeros(rate)
    x[rate // 10] = 1.0
    y = steel_side(x, rate)
    assert np.argmax(abs(y) > 1.0e-6) == rate // 10 + round(0.0052 * rate)
    assert abs(y[rate // 5 :]).max() < 1.0e-10
    p = abs(np.fft.rfft(y))
    assert p[100] < 0.5 * p[1500] and 0.08 < p[1500] < 0.12
    assert not len(steel_side(np.zeros(0), rate))


def chord(width, pan=0.0):
    inst = SteelGuitar.concert(stereo_width=width, sympathetic=0.45, pick_edge=1.0)
    events = [
        (0.15 + j * 0.012, Note(k, 0.53, 0.74).param(string=6 - j)) for j, k in enumerate([43, 47, 50, 55, 59, 67])
    ]
    events.extend(
        [(0.5, Note(69, 0.22, 0.69).param(string=1)), (0.72, Note(67, 0.23, 0.7).param(string=1, legato=True))]
    )
    return Song(Track("g", inst, pan=pan)(place(events)), sample_rate=24000, bpm=60, seed=502, loudness=None).compile()


@pytest.mark.parametrize("pan", [-1.0, -0.3, 0.0, 0.7, 1.0])
def test_dry_chord_has_unchanged_mono_sum_and_timing(pan):
    before, after = chord(0.0, pan), chord(2.0, pan)
    assert before.events == after.events
    i, x, _ = _render_track(before, "g")
    j, y, _ = _render_track(Score.from_json(after.to_json()), "g")
    assert i == j and x.shape == y.shape
    np.testing.assert_allclose(x.sum(0), y.sum(0), rtol=1.0e-6, atol=1.0e-7)
    if abs(pan) == 1.0:
        np.testing.assert_array_equal(x, y)
    else:
        assert np.std(y - x) > 0.001 * np.std(x)
    if not pan:
        np.testing.assert_allclose(y[::-1], _render_track(chord(-2.0), "g")[1], atol=2.0e-8)
