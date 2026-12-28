from fractions import Fraction

import pytest
from notes import Piano, Score, Song, Track, trill


@pytest.mark.parametrize("rate", [0.25, 1.0, 2.0, 12.0])
def test_pair_clock_and_velocities(rate):
    width = Fraction(17, 5)
    music = trill("D4", "Eb4", width, pairs=15, rate_ratio=rate, vel=0.27, end_vel=0.55, gate=0.94)
    assert music.dur == width
    score = Song(Track("keyboard", Piano.grand())(music), bpm=110).compile()
    assert score.events == Score.from_json(score.to_json()).events
    ev = score.events_of("keyboard")
    assert [n.pitch for n in ev] == [62, 63] * 15
    assert (ev[0].vel, ev[-1].vel) == (0.27, 0.55)
    clock = [n.time for n in ev] + [width]
    for i in range(0, 30, 2):
        a, b, c = clock[i : i + 3]
        assert b - a == c - b and ev[i].dur == (b - a) * Fraction(47, 50)
        assert ev[i].vel == ev[i + 1].vel and ev[i + 1].end < c
    assert float(ev[0].dur / ev[-1].dur) == pytest.approx(rate, rel=1.0e-5)


@pytest.mark.parametrize(
    "bad",
    [
        dict(pairs=1),
        dict(pairs=True),
        dict(rate_ratio=17),
        dict(rate_ratio=float("nan")),
        dict(gate=0),
        dict(gate=1.5),
        dict(vel=-1),
        dict(end_vel=True),
        dict(dur=-1),
    ],
)
def test_bad_trill_controls(bad):
    with pytest.raises(ValueError):
        trill(60, 62, **bad)
