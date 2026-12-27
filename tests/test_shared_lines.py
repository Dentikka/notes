import numpy as np
import pytest
from notes.ears import LineShare, SharedLines, find_shared_lines

SR = 16000
N = 6400


def tone(hz):
    return np.sin(2*np.pi*hz*np.arange(N)/SR)


def examples():
    # Calibrate on different pitches at very different levels.
    for i, shift in enumerate((0., 0., -2.5, 0., 2.5, 0., 0., 0.)):
        x = tone(350+120*i)
        if i < 6:
            x += .04*tone(2580+shift)
        yield 10.**(-i)*x


def test_repeated_peak_has_one_vote_per_note():
    peaks = find_shared_lines(examples(), SR)
    assert isinstance(peaks, SharedLines)
    assert peaks.frequencies == (2580.,)
    assert peaks.votes == (6,)
    assert peaks.recordings == 8
    test = .2*tone(2580)+.4*tone(2690)
    saved = test.copy()
    share = peaks.measure(test, 2500., 3000.)
    assert share.power == pytest.approx(.2, abs=1e-6)
    assert share.coverage == share.neighbour_coverage == .025
    assert share.neighbour_power < 1e-7
    np.testing.assert_array_equal(saved, test)


def test_control_peaks_and_unrelated_pitches():
    peaks = find_shared_lines(examples(), SR)
    control = peaks.measure(tone(2595), 2500., 3000.)
    assert control.neighbour_power == pytest.approx(.5, abs=1e-6)
    assert control.power < 1e-7
    strict = find_shared_lines(examples(), SR, support=.8)
    assert strict.bins == ()
    assert strict.measure(tone(2580), 2500., 3000.) == LineShare(0., 0., 0., 0.)
    assert not find_shared_lines([tone(190), tone(345), tone(490)], SR).bins


def test_invariant_to_order_and_amplitude():
    clips = list(examples())
    assert find_shared_lines(clips, SR) == find_shared_lines((-3.*x for x in reversed(clips)), SR)


@pytest.mark.parametrize('bad', [[], [tone(320)], [tone(310), tone(370)], [np.ones(8)]*4,
                                 [tone(510), tone(530), tone(570)[:-1]], [np.zeros(N)]*4,
                                 [np.zeros((2, N))]*3, [np.full(N, np.nan)]*3, [1j*tone(320)]*4])
def test_bad_clips(bad):
    with pytest.raises(ValueError):
        find_shared_lines(bad, SR)


@pytest.mark.parametrize('bad', [np.nan, 0., .5, 1.01, True])
def test_bad_support(bad):
    with pytest.raises(ValueError):
        find_shared_lines(examples(), SR, support=bad)


def test_grid_and_band_checks():
    peaks = find_shared_lines(examples(), SR)
    for low, high in ((0., 0.), (400., 399.), (200., 8100.), (-10., 50.), (10.01, 11.)):
        with pytest.raises(ValueError):
            peaks.measure(tone(360), low, high)
    with pytest.raises(ValueError):
        peaks.measure(tone(360)[:-1], 120., 500.)
    with pytest.raises(ValueError):
        find_shared_lines(examples(), 0)
