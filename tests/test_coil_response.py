import json
from dataclasses import replace

import numpy as np
import pytest
from notes import CoilResponse, Note, PedalDrive, SingleCoilGuitar, Song, Track
from notes.engine import RenderContext, Voice, build_instrument
from notes.ir import Score

RATE = 16000


def voice(guitar, pitch=59, velocity=.75, string=2, seed=171, **kwargs):
    v = Voice(440*2**((pitch-69)/12.), pitch, 2.8, velocity, dict(string=string, **kwargs))
    return guitar.voice(v, RenderContext(RATE, 60), np.random.default_rng(seed))


def test_identity_and_unmarked_scores():
    old = SingleCoilGuitar(fret_damping=1.)
    assert 'response' not in old.to_spec()
    neutral = replace(old, response=CoilResponse())
    for kwargs in ({}, {'bend': 2.}, {'legato': True}, {'palm_mute': True}):
        np.testing.assert_array_equal(voice(old, **kwargs), voice(neutral, **kwargs))
    np.testing.assert_array_equal(voice(replace(old, response=CoilResponse.preset('fsbs')), palm_mute=True),
                                  voice(old, palm_mute=True))


@pytest.mark.parametrize('name', ['fsbs', 'egfx'])
def test_nested_score_and_effect_roundtrip(name):
    inst = SingleCoilGuitar(response=CoilResponse.preset(name), fret_damping=1.,
                            drive_stage=PedalDrive.preset('overdrive'))
    parsed = build_instrument(json.loads(json.dumps(inst.to_spec())))
    assert parsed == inst
    score = Song(Track('neck', inst)(Note(52, 1.).param(string=4))).compile()
    assert Score.from_json(score.to_json()).track('neck').instrument == inst.to_spec()
    np.testing.assert_array_equal(voice(inst, vibrato=.14), voice(parsed, vibrato=.14))


def test_secondary_lifetime_affects_only_second_plane():
    a = SingleCoilGuitar(polarization=0., response=CoilResponse(lifetime=1.1))
    b = replace(a, response=replace(a.response, secondary=2.2))
    np.testing.assert_array_equal(voice(a), voice(b))
    single = voice(a)
    for g, multiple in ((a, 1.), (b, 2.2)):
        second = voice(replace(g, polarization=.32))-single
        assert np.std(second[:1000]) > .01
        if multiple == 1.:
            anchor = np.std(second[2*RATE:])
        else:
            assert np.std(second[2*RATE:]) > 1.8*anchor


def test_common_lifetime_preserves_global_sustain_law_on_plain_string():
    a = SingleCoilGuitar(fret_damping=1., sustain=1.7)
    b = replace(a, response=CoilResponse(lifetime=1.7), sustain=1.)
    np.testing.assert_allclose(voice(a), voice(b), atol=1e-14)


@pytest.mark.parametrize('name', ['fsbs', 'egfx'])
def test_factors_remain_bounded_and_stable_across_fretboard(name):
    response = CoilResponse.preset(name)
    h = np.arange(1., 57.)
    for velocity in (0., .45, .85, 1.):
        for pitch in (40, 45, 50, 55, 59, 64):
            ratio = 2.**(np.arange(25.)[:, None]/12.)
            f = 440.*2**((pitch-69)/12.)*ratio
            colour, first, second = response.factors(f, ratio, velocity, h, h*f)
            assert np.all(np.isfinite(colour)) and colour[0] == 0.
            assert np.all((first >= .25) & (first <= 4.))
            assert np.all((second > first) & (second <= 6.))


def test_velocity_colour_is_a_spectral_change_at_fixed_pitch():
    response = CoilResponse.preset('fsbs')
    h = np.arange(1., 15.)
    hard, *_ = response.factors(220., 1., .85, h, h*220.)
    soft, *_ = response.factors(220., 1., .45, h, h*220.)
    np.testing.assert_allclose(hard-soft, .4*response.touch_colour*np.log2(h))
    assert np.all(hard[1:] > soft[1:])


def test_secondary_corner_does_not_extend_the_fundamental():
    h = np.arange(1., 9.)
    hz = np.array([82., 440., 1200.])[:, None]
    r = CoilResponse(secondary=2., secondary_corner=1400.)
    _, a, b = r.factors(hz, 1., .75, h, h*hz)
    np.testing.assert_array_equal(a[:, 0], b[:, 0])
    assert np.all(np.diff(b/a, axis=1) > 0) and np.all(b/a < 2.)
    g = SingleCoilGuitar(response=replace(r, secondary=1.), fret_damping=1.)
    np.testing.assert_allclose(voice(g), voice(replace(g, response=None)), atol=1e-14)
    with pytest.raises(ValueError):
        replace(r, secondary_corner=-100.)


@pytest.mark.parametrize('bad', [dict(secondary=0.), dict(lifetime=-1.), dict(register=True),
                                 dict(touch=np.nan), dict(secondary=4.01), dict(treble=np.inf),
                                 dict(colour=20.), dict(unknown=0.), 'file'])
def test_invalid_response(bad):
    with pytest.raises(ValueError):
        SingleCoilGuitar(response=bad)
    with pytest.raises(ValueError):
        CoilResponse.preset('direct')
