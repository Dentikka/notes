from fractions import Fraction

import numpy as np
import pytest
from notes.ears.steel_positions import mellow_positions, pick_brightness
from notes.ir.score import NoteEvent


def event(t, pitch=74, wire=1, dur=1, **params):
    return NoteEvent(Fraction(t), Fraction(dur), pitch, .75, 'solo', tuple(dict(string=wire, **params).items()))


LEVELS = [(1, 74, .5, -12.), (1, 74, 1., -8.), (2, 74, .75, -14.),
          (1, 76, .75, -11.), (2, 76, .75, -10.)]


def test_attack_brightness_is_level_independent():
    sr = 24000
    t = np.arange(sr//5)/sr
    x = np.sin(2*np.pi*500*t)+.5*np.sin(2*np.pi*2500*t)
    assert pick_brightness(x, sr) == pytest.approx(10*np.log10(.2), abs=.01)
    assert pick_brightness(-.01*x, sr) == pytest.approx(pick_brightness(x, sr))
    for bad in (x*0., x[:100], x*np.nan):
        with pytest.raises(ValueError):
            pick_brightness(bad, sr)


def test_move_all_or_none_with_legato_and_preview():
    line = (event(0), event(1, 76, legato=True))
    moved = mellow_positions(line, LEVELS, preview=LEVELS)
    assert moved == (event(0, wire=2), event(1, 76, wire=2, legato=True))
    assert mellow_positions(line, LEVELS, max_fret=16) == line
    assert mellow_positions(line, LEVELS, minimum_db=5.) == line
    assert mellow_positions(line, LEVELS[:-1]) == line
    assert mellow_positions(line, LEVELS, preview=LEVELS[:-1]+[(2, 76, .75, -6.)]) == line
    assert mellow_positions(line, LEVELS, preview=[(1, 74, .75, -15.), (2, 74, .75, -7.), *LEVELS[3:]]) == line


def test_skip_overlapping_strings_and_unplayable_shifts():
    line = (event(0, 60, 3, 5), event(1, 67, 2), event(3))
    assert mellow_positions(line, LEVELS) == line
    for part in [(event(0), event(1, 66)), (event(0, palm_mute=True),),
                 (event(0), event(1, 70, damp_strings=(2,)))]:
        assert mellow_positions(part, LEVELS) == part
    for bad in [(event(0, 63),), (event(0, legato=True),), (event(2), event(0))]:
        with pytest.raises(ValueError):
            mellow_positions(bad, LEVELS)
    with pytest.raises(ValueError):
        mellow_positions([event(0)], [(1, 74, .5, np.nan)])
