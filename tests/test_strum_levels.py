import pytest
from notes import SingleCoilGuitar, Song, Track, strum


def levels(gains, direction='up', shape=(None, 2, None, 2, 1, 0)):
    chord = strum(shape, stroke='brush', direction=direction, accent_db=4., string_gain_db=gains)
    events = Song(Track('test', SingleCoilGuitar())(chord)).compile().events
    return {e.param('string'): (e.time, e.vel, e.param('source_gain_db')) for e in events}


@pytest.mark.parametrize('direction', ['up', 'down'])
def test_fret_order_independent_of_stroke(direction):
    offsets = (2., 4., -1., 3., 1., -2.)
    original = levels(None, direction)
    changed = levels(offsets, direction)
    assert changed.keys() == original.keys() == {5, 3, 2, 1}
    for wire, (time, vel, gain) in original.items():
        assert changed[wire][:2] == (time, vel)
        assert changed[wire][2] == pytest.approx(gain + offsets[6-wire])
    single = levels(offsets, direction, (None, None, None, None, 0, None))
    assert single[2][2] == 1.


@pytest.mark.parametrize('bad', [(0.,)*5, (True,)*6, (float('nan'),)*6, (25.,)*6, '000000'])
def test_invalid_gains(bad):
    with pytest.raises(ValueError, match='string_gain_db'):
        levels(bad)
