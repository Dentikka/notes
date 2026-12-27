from fractions import Fraction

import numpy as np
import pytest
from notes import Score, Song, SteelGuitar, Track, strum
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.steel import STIFFNESS, modes


def play(pitch=52, vel=.65, sr=24000, inst=None, **params):
    inst = inst or SteelGuitar()
    v = Voice(440*2**((pitch-69)/12), pitch, .4, vel, params)
    return inst.voice(v, RenderContext(sr, 96), np.random.default_rng(42))


@pytest.mark.parametrize('sr', (8000, 22050, 44100, 48000, 96000))
def test_positions_and_moving_pitch(sr):
    for string, base in enumerate((64, 59, 55, 50, 45, 40), 1):
        for fret in (0, 20):
            y = play(base+fret, sr=sr, string=string, slide=-1, vibrato=.2)
            assert len(y) == round(.4*sr)+round(.09*sr)
            assert np.isfinite(y).all() and np.std(y) > .0001
            assert np.max(abs(y[-4:])) < .01
    assert not np.any(play(vel=0., sr=sr))


def test_string_geometry_and_modes():
    np.testing.assert_array_equal(play(), play(string=4))
    assert not np.array_equal(play(), play(string=5))
    for k in range(6):
        h, f, _, rate, _ = modes(k, 12, 220., .9, 24000)
        assert f[0] == 220
        assert np.isclose(f[1], 440*np.sqrt((1+16*STIFFNESS[k])/(1+4*STIFFNESS[k])))
        assert np.all(rate > 0) and np.all(f < 12000) and len(f) == len(h)


def test_timbre_and_dynamics():
    def colour(x):
        power = abs(np.fft.rfft(x[:2400]*np.hanning(2400)))**2
        return power[150:].sum()/power.sum()
    soft = play(vel=.35)
    medium = play(vel=.63)
    hard = play(vel=.9)
    assert np.std(hard) > np.std(medium) > np.std(soft)
    assert colour(hard) > 2*colour(soft)
    assert colour(play(pick_hardness=.95)) > colour(play(pick_hardness=.1))
    assert not np.array_equal(play(pick_position=.21), play(pick_position=.3))
    assert np.std(play(legato=True)) < np.std(play())
    assert np.std(play(inst=SteelGuitar(sustain=.3))[-3000:]) < np.std(play()[-3000:])
    for vel in (.35, .63, .9):
        np.testing.assert_allclose(play(vel=vel+1e-8), play(vel=vel-1e-8), atol=1e-5)


def test_contact_and_curves():
    no_contact = SteelGuitar(contact=0.)
    assert np.std(play()[:2400]-play(inst=no_contact)[:2400]) > .001
    np.testing.assert_array_equal(play(legato=True), play(inst=no_contact, legato=True))
    np.testing.assert_array_equal(play()[9600:], play(inst=no_contact)[9600:])
    np.testing.assert_allclose(play(), play(pitch_points=((0., 0.),)), atol=1.e-6)
    assert not np.array_equal(play(), play(bend=2.))
    assert SteelGuitar().choke_group_for(56, {'string': 2}) == 'string-2'
    assert SteelGuitar().choke_group_for(56, {}) is None
    assert SteelGuitar(damp_replucks=False).choke_group_for(56, {'string': 2}) is None


@pytest.mark.parametrize('key,value', [('sustain', 0), ('contact', -1), ('release', False), ('level', np.nan),
                                       ('pick_position', .6), ('pick_hardness', np.inf), ('damp_replucks', 1)])
def test_bad_settings(key, value):
    with pytest.raises(ValueError):
        SteelGuitar(**{key: value})


@pytest.mark.parametrize('params', [dict(string=True), dict(string=7), dict(string=2.5), dict(string=None),
                                    dict(pick_hardness=1.1), dict(pick_position=0)])
def test_bad_note(params):
    with pytest.raises(ValueError):
        play(**params)


def test_strum_direction_gaps_and_json():
    shape = (None, 3, 2, None, 1, 0)
    inst = SteelGuitar(pick_hardness=.43)
    assert build_instrument(inst.to_spec()) == inst
    for direction, pitches, strings in [('down', [48, 52, 60, 64], [5, 4, 2, 1]),
                                        ('up', [64, 60, 52, 48], [1, 2, 4, 5])]:
        music = strum(shape, dur=2, spread=Fraction(1, 8), direction=direction, vel=.7)
        score = Song(Track('g', inst)(music), sample_rate=24000, bpm=120, seed=441).compile()
        events = sorted(score.events, key=lambda e: e.time)
        assert [e.pitch for e in events] == pitches
        assert [dict(e.params)['string'] for e in events] == strings
        assert [e.time*32 for e in events] == [0, 1, 3, 4]
        assert all(e.end == 2 and e.vel == .7 for e in events)
        np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    assert strum((None, None, None, 0, None, None)).dur == 1


@pytest.mark.parametrize('shape', [(None,)*6, (0,)*5, (False,)*6, (-1,)*6, (25,)*6])
def test_bad_strum(shape):
    with pytest.raises(ValueError):
        strum(shape)


@pytest.mark.parametrize('kwargs', [dict(direction='left'), dict(spread=-1), dict(spread=1)])
def test_bad_stroke(kwargs):
    with pytest.raises(ValueError):
        strum((0,)*6, **kwargs)
