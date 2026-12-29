import numpy as np
import pytest
from notes import Note, Score, Song, rock_guitar
from notes.ears import fit_finger_pulses
from notes.engine import render_score
from notes.engine.articulation import pitch_curve
from notes.rock import finger_vibrato


def test_individual_pushes_are_continuous_and_recoverable():
    sr = 24000
    rows = ((.32, .41, .5, .61), (.51, .63, .73, .45), (.75, .83, .91, .54))
    z = pitch_curve(dict(vibrato_pulses=rows), sr, sr)
    assert z.min() == 0 and z.max() == pytest.approx(.61)
    assert z[round(.5*sr)] == 0
    x = np.sin(np.cumsum(440*np.exp2(z/12)*2*np.pi/sr))
    fitted = fit_finger_pulses(x, sr, 69)
    assert len(fitted) == 3
    np.testing.assert_allclose(np.array(fitted)[:, 1], np.array(rows)[:, 1], atol=.015)
    np.testing.assert_allclose(np.array(fitted)[:, 3], np.array(rows)[:, 3], atol=.07)
    assert not fit_finger_pulses(np.zeros(sr), sr, 69)
    assert not fit_finger_pulses(x, sr, 67)


def test_pushes_preserve_rng_and_bends():
    a, b = [np.random.default_rng(42) for _ in range(2)]
    p = dict(bend=1., vibrato=.12)
    pitch_curve(p, 24000, 24000, vibrato_shape="push", rng=a)
    z = pitch_curve(dict(p, vibrato_pulses=((.3, .4, .5, .25),)), 24000, 24000, vibrato_shape="push", rng=b)
    assert a.random() == b.random()
    assert z[9600] == pytest.approx(1.25)
    for bad in ((), ((0, .1, .2, np.nan),), ((0, .1, .2, .2), (.15, .2, .4, .1)), ((0, 0, 1, 1),)):
        with pytest.raises(ValueError, match="vibrato_pulses"):
            pitch_curve(dict(vibrato_pulses=bad), 4000, 24000)


def test_finger_style_replay_and_short_notes(tmp_path):
    assert finger_vibrato(.2) == ()
    assert finger_vibrato(1.5, seed=3) != finger_vibrato(1.5, seed=4)
    for length in (.4, .9, 2., 20.):
        rows = finger_vibrato(length, seed=1)
        assert 0 < rows[0][0] < rows[-1][2] <= length
        pitch_curve(dict(vibrato_pulses=rows), 4000, 24000)
    line = Note(69, 1.5) + Note(71, 1.).param(vibrato=0.)
    s = Song(rock_guitar("lead", finger=.8)(line), bpm=60, sample_rate=24000).compile()
    assert s.events[0].param("vibrato_pulses")
    assert s.events[1].param("vibrato_pulses") is None
    path = tmp_path / "vibrato.json"
    s.to_json(path)
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(path)).audio)
    with pytest.raises(ValueError):
        rock_guitar("rhythm", "left", finger=1.)
