from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Piano, PianoAnchor, Song, Track, VoicedPiano
from notes.engine import RenderContext, Voice, render_score
from notes.ir import Score


def piano():
    return VoicedPiano(times=(.02, .25), anchors=(
        PianoAnchor(72, .6, 6., ((0., 4.), (0., -2.))),
        PianoAnchor(60, .8, 2., ((0., 8.), (0., 4.))),
        PianoAnchor(60, .2, -2., ((0., 2.), (0., 0.)))))


def voice(inst, pitch=66, **params):
    note = Voice(440*2**((pitch-69)/12), pitch, .4, .5, params)
    return inst.voice(note, RenderContext(22050, 60), np.random.default_rng(42))


def test_velocity_brackets_are_key_specific_and_fade_outside_range():
    source = piano()
    gain, points = source.correction(66., .5)
    assert gain == pytest.approx(3.)
    np.testing.assert_allclose(points, [[.02, 1., 10**(4.5/20)], [.25, 1., 1.]])
    assert source.correction(78., .5)[0] == pytest.approx(3.)
    assert source.correction(84., .5) == (0., ())
    assert source.correction(60., 1.)[0] == 2.


def test_accepted_piano_bypass_and_independent_balance():
    original = Piano(model='hammer_damped')
    source = piano()
    np.testing.assert_array_equal(voice(original), voice(VoicedPiano()))
    np.testing.assert_array_equal(voice(original), voice(replace(source, voicing_amount=0, balance_amount=0)))
    np.testing.assert_array_equal(voice(original, 45), voice(source, 45))
    expected = voice(original)*10**(3./20)
    np.testing.assert_allclose(voice(source, partial_gain_points=[]), expected)
    np.testing.assert_allclose(voice(replace(source, voicing_amount=0)), expected)
    assert not np.allclose(voice(source), expected)


def test_piano_anchor_score_roundtrip():
    score = Song(Track('piano', piano())(Note(66, .35, .5)), sample_rate=22050).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


@pytest.mark.parametrize('rate', [8000, 22050, 44100, 48000])
def test_attack_only_preserves_ring_and_release_with_manual_controls(rate):
    source = piano().attack_only()
    v = Voice(440., 69., .5, .75, {'contact_oversample': 2, 'impact_gain': .001})
    ctx = RenderContext(rate, 60)
    adjusted = source.voice(v, ctx, np.random.default_rng(42))
    control = Piano(model='hammer_damped').voice(v, ctx, np.random.default_rng(42))
    cut = int(np.ceil(rate*.095))
    assert not np.array_equal(adjusted[:cut], control[:cut])
    np.testing.assert_array_equal(adjusted[cut:], control[cut:])
    with pytest.raises(ValueError, match='end'):
        source.attack_only(.02)


def test_bad_voicing_rejected():
    source = piano()
    for bad in [dict(times=(.25, .02)), dict(anchors=source.anchors*2), dict(voicing_amount=np.nan),
                dict(model='legacy'), dict(times=(.1,)), dict(balance_amount=True)]:
        with pytest.raises(ValueError):
            replace(source, **bad)
    with pytest.raises(ValueError):
        PianoAnchor(60, .7, 0., ((np.inf,),))
