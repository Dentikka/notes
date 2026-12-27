import numpy as np
import pytest
from notes.ears import check_note_onset


def hit(sr, start, frequency):
    t = np.arange(sr*2)/sr-start
    return np.sin(2*np.pi*frequency*t)*np.exp(-5*np.maximum(0., t))*(t >= 0.)


@pytest.mark.parametrize('rate', [8000, 22050, 44100, 48000])
@pytest.mark.parametrize('hz', [110., 880., 2093.])
def test_isolated_normal_and_mistimed_strikes(rate, hz):
    onset = .52
    a = hit(rate, onset, hz)
    saved = a.copy()
    result = check_note_onset(a, rate, hz, onset)
    assert result.usable and abs(result.offset) < .02
    np.testing.assert_array_equal(a, saved)
    for lag in (-.058, .143):
        x = hit(rate, onset+lag, hz)
        check = check_note_onset(x, rate, hz, onset)
        assert not check.usable and check.offset == pytest.approx(lag, abs=.02)
        assert check.peak_time == pytest.approx(lag, abs=.02)


def test_quiet_anchor_has_no_usable_timing():
    for x in (np.zeros(16000), np.random.default_rng(42).standard_normal(16000)*.01):
        assert not check_note_onset(x, 16000, 440., .3).usable


@pytest.mark.parametrize('hz,at', [(440., .12), (440., .99), (1., .3), (8000., .3), (440., np.nan)])
def test_bad_onset_window(hz, at):
    with pytest.raises(ValueError):
        check_note_onset(np.zeros(16000), 16000, hz, at)
