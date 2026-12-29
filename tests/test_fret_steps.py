from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Song, SteelGuitar, Track, place
from notes.ears.fret_steps import (
    FretStep,
    fit_hammer_level,
    fit_hammer_response,
    fret_steps,
    hammer_bands,
    voice_steel_hammers,
)
from notes.engine import build_instrument, render_score


@pytest.mark.parametrize("rate", [12000, 44100])
@pytest.mark.parametrize("step", [-2, 1, 3])
def test_drill(rate, step):
    t = np.arange(rate)/rate
    pitch = np.where(t < .3, 70, 70+step)
    x = np.sin(np.cumsum(440*2**((pitch-69)/12)*2*np.pi/rate))*np.where(t < .3, 1., .5)
    hit, = fret_steps(x, rate, step=step)
    assert hit.pitch == 70+step and hit.interval == step
    assert hit.change == pytest.approx(.3, abs=.015)
    assert hit.fret_level_db == pytest.approx(-6., abs=.3)
    assert not fret_steps(x, rate, step=-step)


def test_recover_octave_needs_actual_odd_partial():
    t = np.arange(12000)/12000
    before = np.sin(2*np.pi*440*2**((55-69)/12)*t)
    phase = 2*np.pi*440*2**((56-69)/12)*t
    octave = np.sin(2*phase)
    weak = np.where(t < .3, before, octave+.09*np.sin(3*phase))
    assert not fret_steps(weak, 12000, open_pitch=50)
    hit, = fret_steps(weak, 12000, open_pitch=50, recover=True)
    assert hit.pitch == 56 and hit.change == pytest.approx(.3, abs=.015)
    assert not fret_steps(np.where(t < .3, before, octave), 12000, open_pitch=50, recover=True)
    with pytest.raises(ValueError):
        fret_steps(weak, 12000, recover=1)


def test_pool_frets():
    data = [FretStep(.1, 65, -2.), FretStep(.5, 66, -4.)] + [FretStep(.8, 67, -8.)]*6
    assert fit_hammer_level(data) == -4.
    for bad in [data[:2], [*data, FretStep(.4, 68, 0., -1)]]:
        with pytest.raises(ValueError):
            fit_hammer_level(bad)
    assert not fret_steps(np.zeros(24000), 24000)
    with pytest.raises(ValueError):
        fret_steps(np.zeros(24000), 24000, step=0)


def test_position_level_repeats_and_replacement():
    g = SteelGuitar.concert(hammer_levels=((5, 1, 3, -5.), (6, 2, 2, -3.), (6, 1, 8, -1.)))
    assert 'hammer_levels' not in SteelGuitar.concert().to_spec()
    steps = [FretStep(t, k, db) for t, k, db in [(.2, 41, -2.), (.4, 41, -4.), (.6, 42, -5.), (.8, 43, -1.)]]
    x = np.sin(np.arange(12000)*2*np.pi*90/12000)
    m = voice_steel_hammers(g, [(6, x, 12000, steps)], position_levels=True)
    assert m.match_fret_level and m.hammer_levels == ((5, 1, 3, -5.), (6, 2, 2, -3.), (6, 1, 1, -3.))
    assert build_instrument(m.to_spec()) == m
    for bad in [m.hammer_levels*2, [(6, 2, 1, -5.)], [(5, 1, 3, np.nan)], [(1, 3, 5)]]:
        with pytest.raises(ValueError, match='hammer_levels'):
            replace(g, hammer_levels=bad)


def test_hammer_level_priority():
    base = SteelGuitar.concert(hammer_on_db=-2.)
    tuned = replace(base, hammer_levels=((6, 1, 3, -7.),))

    def signal(inst, start=42, **params):
        phrase = place([(0, Note(start, .15, .66).param(string=6)),
                        (.15, Note(43, .2, .66).param(string=6, legato=True, **params))])
        s = Song(Track("test", inst)(phrase), bpm=60, sample_rate=24000, loudness=None).compile()
        return render_score(s).audio

    np.testing.assert_array_equal(signal(tuned), signal(base, fret_level_db=-7.))
    np.testing.assert_array_equal(signal(tuned, fret_level_db=-2.), signal(base))
    np.testing.assert_array_equal(signal(tuned, 41), signal(base, 41))


def test_automatic_hammer_drills():
    def drill(start, ratio):
        x = []
        t = np.arange(12000)/12000
        for key in range(start, start+3):
            f = 440*2**((np.where(t < .3, key, key+1)-69)/12)
            x.append(np.sin(np.cumsum(f*2*np.pi/12000))*np.where(t < .3, 1., ratio))
        return np.concatenate(x)

    g = SteelGuitar.concert(hammer_on_db=-2., hammer_response=((2, 2, 5, 0., 0., 1., 1., 2.),))
    a, b = drill(64, .5), drill(59, .8)
    m = voice_steel_hammers(g, [(1, a, 12000), (2, b, 12000)])
    assert m.hammer_on_db == pytest.approx((-6., -1.94, -2., -2., -2., -2.), abs=.35)
    assert m.hammer_response[0] == g.hammer_response[0]
    assert {row[0] for row in m.hammer_response} == {1, 2}
    assert build_instrument(m.to_spec()) == m
    assert voice_steel_hammers(m, [(1, a, 12000), (2, b, 12000)]) == m
    for bad in [(), (0.,)*5, (0.,)*5+(np.nan,), (0.,)*5+(True,)]:
        with pytest.raises(ValueError, match="hammer_on_db"):
            replace(g, hammer_on_db=bad)
    for bad in [[], [(0, a, 12000)], [(1, a, 12000, [])], [(1, a, 12000, [FretStep(.3, 60, 0.)])]]:
        with pytest.raises(ValueError):
            voice_steel_hammers(g, bad)


def test_hammer_response_interpolation_and_limits():
    t = np.arange(6000)/12000
    step = FretStep(.1, 69, -1.)
    a = np.sin(2*np.pi*440*t)
    b = np.sin(2*np.pi*880*t)
    ref = hammer_bands(a+b*.1, 12000, step)
    syn = hammer_bands(a+b*.5, 12000, step)
    table = fit_hammer_response([(1, step, ref, syn)])
    assert [row[:3] for row in table] == [(1, 1, fret) for fret in (4, 5, 6)]
    assert table[1][4] == -8.
    for bad in [[], [(1, step, ref, syn[:1])], [(1, replace(step, interval=-1), ref, syn)]]:
        with pytest.raises(ValueError):
            fit_hammer_response(bad)
    with pytest.raises(ValueError):
        hammer_bands(a*0, 12000, step)
    base = SteelGuitar.concert()
    tuned = replace(base, hammer_response=table)
    assert "hammer_response" not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in [table*2, [(1, 2, 1, 0., 0., 0., 0., 0.)], [(1, 1, 5, 0., np.nan, 0., 0., 0.)]]:
        with pytest.raises(ValueError, match="hammer_response"):
            replace(base, hammer_response=bad)

    def play(instrument, start, wire=1, linked=True):
        music = place([(0, Note(start, .2).param(string=wire)),
                       (.2, Note(69, .3).param(string=wire, legato=linked))])
        return render_score(Song(Track("part", instrument)(music), bpm=60, sample_rate=24000,
                                 loudness=None).compile()).audio

    for args in [(67,), (70,), (68, 2), (68, 1, False)]:
        np.testing.assert_array_equal(play(base, *args), play(tuned, *args))
    x, y = play(base, 68), play(tuned, 68)
    np.testing.assert_array_equal(x[:, :4800], y[:, :4800])
    assert not np.array_equal(x, y)


def test_hammer_level_applies_only_to_ascending_links():
    g = SteelGuitar.concert()
    assert "hammer_on_db" not in g.to_spec()
    tuned = replace(g, hammer_on_db=-6.)
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in [True, -25., 7., np.nan]:
        with pytest.raises(ValueError, match="hammer_on_db"):
            replace(g, hammer_on_db=bad)

    def signal(inst, key=70, **params):
        melody = place([(0, Note(69, .2, .75).param(string=1)),
                        (.2, Note(key, .3, .75).param(string=1, legato=True, **params))])
        score = Song(Track("test", inst)(melody), bpm=60, sample_rate=24000, loudness=None).compile()
        return render_score(score).audio

    np.testing.assert_array_equal(signal(g, 67), signal(tuned, 67))
    np.testing.assert_array_equal(signal(g, fret_level_db=-6.), signal(tuned))
    np.testing.assert_array_equal(signal(g, fret_level_db=-2.), signal(tuned, fret_level_db=-2.))
    assert np.linalg.norm(signal(tuned)[:, 5400:]) < np.linalg.norm(signal(g)[:, 5400:])
