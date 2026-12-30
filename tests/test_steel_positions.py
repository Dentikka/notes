from fractions import Fraction

import numpy as np
import pytest
from notes.ears.steel_positions import mellow_positions, pick_brightness, verify_positions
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


def test_render_verification_keeps_links_together():
    from notes import Note, Song, SteelGuitar, Track

    tempo = Song(Track('solo', SteelGuitar())(Note(74, 2)), bpm=60).compile().tempo_map()
    line = (event(0), event(1, 76, legato=True))
    moved = mellow_positions(line, LEVELS)
    sr = 24000
    t = np.arange(sr)/sr
    low, high = np.sin(2*np.pi*500*t), np.sin(2*np.pi*2500*t)
    x, y = low+.5*high, low+.2*high
    for last, target in [(y, moved), (low+.8*high, line), (y*.25, line), (0*y, line)]:
        assert verify_positions(line, moved, tempo, np.r_[x, x], np.r_[y, last], sr) == target
    with pytest.raises(ValueError):
        verify_positions(line, moved, tempo, x, y, sr)
