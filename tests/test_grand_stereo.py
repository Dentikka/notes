from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Piano, Score, Song, Track, place
from notes.ears import fit_grand_pair
from notes.engine import build_instrument
from notes.engine.grand_stereo import keyboard_side
from notes.engine.mixer import _render_track


def score(width, *, pan=0.0, spread=1.0, rate=16000, notes=None, **kw):
    inst = Piano.grand(
        register_model="balanced", damper_model="graded", stereo_width=width, keyboard_spread=spread, sustain=0.8, **kw
    )
    if notes is None:
        notes = [(0.0, Note(43, 0.32, 0.6)), (0.12, Note(72, 0.37, 0.57)), (0.45, Note(43, 0.23, 0.7))]
    return Song(
        Track("p", inst, pan=pan, gain=-4.5)(place(notes)), bpm=60, seed=594, sample_rate=rate, loudness=None
    ).compile()


def stem(s):
    return _render_track(s, "p")[1]


def test_measured_pair_is_mono_compatible_and_replayable():
    sr = 16000
    phase = np.arange(sr)*2*np.pi*200/sr
    mid = np.sin(phase)
    side = .13*mid + .43*np.cos(phase)
    x = np.stack((mid-side, mid+side))
    rows = fit_grand_pair([(key, x) for key in [48, 60, 72]], sr)
    np.testing.assert_allclose(np.array(rows)[:, 1:], [[.13, .43, .43]]*3, atol=1e-10)
    s = score(1., pair_profile=rows)
    y = stem(s)
    np.testing.assert_array_equal(y, stem(Score.from_json(s.to_json())))
    np.testing.assert_allclose(y.mean(0), stem(score(0.)).mean(0), atol=1e-7)
    np.testing.assert_array_equal(y[::-1], stem(score(-1., pair_profile=rows)))
    assert "pair_profile" not in Piano.grand().to_spec()
    for bad in ([(55, 0., 0.)], [rows[1], rows[0]], [(48, .1, np.nan, .8)]):
        with pytest.raises(ValueError, match="pair_profile"):
            Piano.grand(pair_profile=bad)
    for bad in (mid, -x[:1], x[:, :100], np.stack([mid, -mid])):
        with pytest.raises(ValueError):
            fit_grand_pair([(k, bad) for k in (48, 60, 72)], sr)


def test_virtual_pair_parameters():
    assert "stereo_width" not in Piano.grand().to_spec()
    assert "keyboard_spread" not in Piano.grand().to_spec()
    g = Piano.grand(stereo_width=-0.7, keyboard_spread=0.5)
    assert build_instrument(g.to_spec()) == g
    with pytest.raises(ValueError, match="stereo_width"):
        Piano(stereo_width=0.7)
    with pytest.raises(ValueError, match="keyboard_spread"):
        Piano.grand(keyboard_spread=0.0)
    for bad in (True, -1.1, 1.1, np.nan, "x"):
        with pytest.raises(ValueError, match="stereo_width"):
            replace(g, stereo_width=bad)
        with pytest.raises(ValueError, match="keyboard_spread"):
            replace(g, keyboard_spread=bad)


@pytest.mark.parametrize("rate", [16000, 44100])
def test_virtual_pair_mirrors_and_round_trips(rate):
    s = score(0.85, rate=rate)
    x = stem(s)
    assert np.std(x[0] - x[1]) > 0.1 * np.std(x)
    np.testing.assert_array_equal(x, stem(Score.from_json(s.to_json())))
    np.testing.assert_allclose(x[::-1], stem(score(-0.85, rate=rate)), atol=2.0e-8)
    for k in (36, 76):
        y = stem(score(1.0, rate=rate, notes=[(0.4, Note(k, 0.35, 0.6))]))
        assert (np.linalg.norm(y[0]) > np.linalg.norm(y[1])) == (k < 60)


@pytest.mark.parametrize("pan", [-1.0, -0.35, 0.0, 0.61, 1.0])
def test_keyboard_fold_down_with_pedal_and_ring(pan):
    def play(amount):
        s = score(amount, pan=pan, restrike=1.0, sympathetic=0.32, unison_motion=1.0)
        channel = replace(s.tracks[0], sustain_pedal=((0, 1.0), (0.6, 0.0)))
        return stem(replace(s, tracks=(channel,)))

    x, y = play(0.0), play(1.0)
    assert x.shape == y.shape
    np.testing.assert_allclose(x.sum(0), y.sum(0), rtol=2.0e-6, atol=1.0e-7)
    if abs(pan) == 1.0:
        np.testing.assert_array_equal(x, y)


def test_quadrature_stays_inside_gate_and_tracks_both_sides():
    rate = 24000
    t = np.arange(rate) / rate
    for hz in (100.0, 600.0):
        x = np.cos(2 * np.pi * hz * t)
        side = keyboard_side(x, rate, 60, 0.0)
        assert side[0] == side[-1] == 0.0
        assert (side @ np.sin(2 * np.pi * hz * t) > 0.0) == (hz < 205.0)
    for n in (0, 1, 7, 100):
        a = keyboard_side(np.zeros(n), rate, 60)
        assert a.shape == (n,) and not a.any()
