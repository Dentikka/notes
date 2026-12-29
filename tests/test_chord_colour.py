import numpy as np
import pytest
from notes import SingleCoilGuitar, Song, Track, strum
from notes.ears import fit_flatwound_bloom
from notes.engine import RenderContext, Voice


def test_strum_controls_override_track():
    shape = (None, None, 0, 2, 1, 1)
    g = SingleCoilGuitar.flatwound(flatwound_bloom=1.)
    phrase = strum(shape).param(flatwound_bloom=.375)
    score = Song(Track("test", g)(phrase), bpm=100).compile()
    assert len(score.events) == 4
    for e in score.events:
        assert e.param("flatwound_bloom") == .375

    def play(instrument, **kw):
        v = Voice(220., 57, .6, .75, dict(string=3, **kw))
        return instrument.voice(v, RenderContext(24000, 60), np.random.default_rng(42))

    soft = SingleCoilGuitar.flatwound()
    np.testing.assert_array_equal(play(g, flatwound_bloom=0.), play(soft))
    np.testing.assert_array_equal(play(soft, flatwound_bloom=1.), play(g))
    for value in (True, -1, 1.01, np.inf, np.nan, "0"):
        with pytest.raises(ValueError, match="flatwound_bloom"):
            play(g, flatwound_bloom=value)
    with pytest.raises(ValueError, match="flatwound_bloom"):
        play(SingleCoilGuitar(), flatwound_bloom=1.)


@pytest.mark.parametrize("sr", [8000, 22050, 44100, 48000, 96000])
def test_colour_is_relative_and_monotonic(sr):
    t = np.arange(sr//2)/sr
    low = np.sin(2*np.pi*200*t)
    top = .1*np.sin(2*np.pi*2400*t)
    a, b = low+top, low+2*top
    assert fit_flatwound_bloom(a, a, b, sr) == 0.
    assert fit_flatwound_bloom(b, a, a, sr) == 0.
    assert fit_flatwound_bloom(b, a, b, sr) > .95
    mid = low+np.sqrt(2)*top
    value = fit_flatwound_bloom(np.pad(-.05*mid, (round(sr*.08), 0)), 4*a, -.2*b, sr)
    assert .44 < value < .56


def test_colour_rejects_bad_audio():
    x = np.ones(8000)
    for bad in (x[:100], np.zeros_like(x), x[None], x*np.inf, np.r_[x[:7500]*0, x[:500]], np.r_[1., x*0]):
        with pytest.raises(ValueError):
            fit_flatwound_bloom(bad, x, x, 8000)
    with pytest.raises(ValueError):
        fit_flatwound_bloom(x, x, x, 7000)
