from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Song, SteelGuitar, Track, place
from notes.ears.fret_steps import FretStep, fit_hammer_level, fret_steps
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


def test_pool_frets():
    data = [FretStep(.1, 65, -2.), FretStep(.5, 66, -4.)] + [FretStep(.8, 67, -8.)]*6
    assert fit_hammer_level(data) == -4.
    for bad in [data[:2], [*data, FretStep(.4, 68, 0., -1)]]:
        with pytest.raises(ValueError):
            fit_hammer_level(bad)
    assert not fret_steps(np.zeros(24000), 24000)
    with pytest.raises(ValueError):
        fret_steps(np.zeros(24000), 24000, step=0)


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
