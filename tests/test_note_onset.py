import numpy as np
import pytest
from notes.ears import check_note_onset, key_onset, pluck_onset
from notes.ears.steel_dispersion import fit_bass_dispersion, fit_steel_dispersion


@pytest.mark.parametrize("rate", [16000, 44100, 96000])
def test_key_onset_ignores_rumble_and_channel_cancellation(rate):
    t = np.arange(rate)/rate
    rumble = .025*np.sin(2*np.pi*52*t)
    key = .004*np.sin(2*np.pi*880*t)*((t >= .523) & (t < .57))
    for x in (rumble+key, np.stack([rumble+key, rumble-key])):
        assert abs(key_onset(x, rate, 880., .5)/rate-.523) < .008
    assert key_onset(rumble, rate, 880., .5) is None
    assert key_onset(key, rate, 880., .25) is None
    with pytest.raises(ValueError):
        key_onset(key, rate, 880., .02)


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


@pytest.mark.parametrize("rate", [16000, 24000, 44100, 48000])
def test_pluck_onset_skips_unrelated_early_noise(rate):
    x = .18*hit(rate, .04, 290.) + hit(rate, .88, 165.)
    saved = x.copy()
    i = pluck_onset(x, rate, 164.81)
    assert i/rate == pytest.approx(.88, abs=.006)
    np.testing.assert_array_equal(x, saved)
    assert pluck_onset(hit(rate, .04, 290.), rate, 164.81) is None
    assert pluck_onset(np.zeros(rate), rate, 165.) is None
    assert pluck_onset(np.ones(100), rate, 165.) is None
    assert pluck_onset(hit(rate, 0., 41.2), rate, 41.2) == 0


@pytest.mark.parametrize("fit,key", [(fit_bass_dispersion, 43), (fit_steel_dispersion, 64)])
def test_aligned_dispersion_uses_supported_strike(fit, key):
    sr = 24000
    t = np.arange(sr)/sr
    notes = []
    for fret in (1, 4, 9):
        hz = 440.*2**((key+fret-69)/12.)
        b = .000031*2**(fret/6.)
        y = sum(np.sin(2*np.pi*t*hz*h*np.sqrt(1.+b*h*h))/h for h in range(1, 10))
        notes.append((1, fret, np.r_[np.zeros(sr), y]))
    result = fit([*notes, (1, 0, np.zeros(sr))], sr, align=True)
    assert result.rejected == 1
    assert result.frets_used[0] == 3
    assert result.open_stiffness[0] == pytest.approx(.000031, abs=1.e-6)
    with pytest.raises(ValueError, match="align"):
        fit(notes, sr, align=1)


@pytest.mark.parametrize('hz,at', [(440., .12), (440., .99), (1., .3), (8000., .3), (440., np.nan)])
def test_bad_onset_window(hz, at):
    with pytest.raises(ValueError):
        check_note_onset(np.zeros(16000), 16000, hz, at)
