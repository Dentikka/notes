import json

import numpy as np
import pytest
from notes import FingerHand, FingerStyle, Note, Score, Song, rock_guitar
from notes.ears import fit_finger_hand, fit_finger_pulses, fit_finger_style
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


def test_learned_pushes_transfer_without_audio(tmp_path):
    sr = 24000
    motion = ((.3, .4, .49, .6), (.5, .6, .69, .4), (.7, .8, .89, .41))
    curve = pitch_curve(dict(vibrato_pulses=motion), sr, sr)
    takes = [(k, np.sin(np.cumsum(440*np.exp2((k-69+curve)/12)*2*np.pi/sr))) for k in (64, 69, 73)]
    style = fit_finger_style(takes, sr)
    assert style.period == pytest.approx(.2, abs=.015)
    assert style.first_depth > style.depth+.1
    assert not style.pulses(.32)
    assert style.pulses(2., seed=56) == style.pulses(2., seed=56)
    assert style.pulses(2., seed=56) != style.pulses(2., seed=57)
    with pytest.raises(ValueError):
        fit_finger_style(takes[:2], sr)
    lead = rock_guitar("solo", finger=style)
    score = Song(lead(Note(71, 1.5)), bpm=60, sample_rate=sr).compile()
    assert score.events[0].param("vibrato_pulses")[0][0] == style.delay
    path = tmp_path / "style.json"
    score.to_json(path)
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(path)).audio)


def test_style_boundaries():
    for bad in (0., np.nan, True, 2.01):
        with pytest.raises(ValueError, match="period"):
            FingerStyle(.2, bad, .8, .5, .65, .68)
    style = FingerStyle(.2, .1, 1., .9, 2., 2.)
    pulses = style.pulses(20., strength=2.)
    assert pulses[-1][2] <= 20. and max(p[-1] for p in pulses) <= 3.
    pitch_curve(dict(vibrato_pulses=pulses), 1000, 8000)
    with pytest.raises(ValueError):
        rock_guitar("chords", "right", finger=style)


def test_finger_hand_separates_first_and_later_cycles():
    sr = 24000
    motion = ((.24, .33, .42, .55), (.54, .63, .72, .5), (.74, .83, .92, .4), (.94, 1.03, 1.12, .5))
    curve = pitch_curve(dict(vibrato_pulses=motion), round(sr*1.35), sr)
    takes = [(1, k, np.sin(np.cumsum(440*np.exp2((k-69+curve)/12)*2*np.pi/sr))) for k in (65, 69, 73)]
    hand = fit_finger_hand(takes, sr)
    assert FingerHand.from_dict(json.loads(json.dumps(hand.to_dict()))) == hand
    with pytest.raises(ValueError):
        FingerHand.from_dict({"strings": []})
    assert hand.strings[0][1].period == pytest.approx(.2, abs=.015)
    assert hand.strings[0][2] == pytest.approx(.3, abs=.015)
    a = hand.pulses(1.5, wire=1, seed=2)
    assert a[1][1]-a[0][1] == pytest.approx(.3, abs=.015)
    assert hand.pulses(1.5, wire=3) == hand.fallback.pulses(1.5)
    s = Song(rock_guitar("lead", finger=hand)(Note(69, 1.5).param(string=1)), bpm=60).compile()
    assert s.events[0].param("vibrato_pulses")[0][0] == hand.strings[0][1].delay
    for bad in (takes[:2], [(7, 69, takes[0][2])]):
        with pytest.raises(ValueError):
            fit_finger_hand(bad, sr)
    with pytest.raises(ValueError):
        FingerHand(hand.fallback, hand.strings*2)
    for length in (.2, .5, .61, .8, 1.1, 1.8):
        rows = hand.pulses(length, wire=1)
        if rows:
            assert rows[-1][2] <= length
            pitch_curve(dict(vibrato_pulses=rows), 4000, 24000)
