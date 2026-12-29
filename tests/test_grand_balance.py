import numpy as np
import pytest
from notes import Piano
from notes.ears import KeyBalance, fit_grand_balance, key_balance
from notes.engine import build_instrument


def test_key_balance_separates_harmonic_and_overall_gain():
    t = np.arange(24000)/24000
    low = np.sin(2*np.pi*440*t)
    high = np.sin(2*np.pi*880*t)
    ref = np.stack((low+high, low-high))
    measurement = key_balance(ref, .5*low+high, 24000, 69, .65)
    assert measurement.total_db == pytest.approx(10*np.log10(2/1.25), abs=.01)
    assert measurement.fundamental_db == pytest.approx(20*np.log10(2.), abs=.01)
    for x in (ref*0., ref*np.nan, ref[:, :1200]):
        with pytest.raises(ValueError):
            key_balance(x, low, 24000, 69, .65)


def test_balance_ignores_recording_gain_and_pools_repeated_strikes():
    source = Piano.grand(register_model="balanced", damper_model="graded", stereo_width=.82)
    def fitted(offset):
        a = KeyBalance(60, .4, offset+1, offset+3)
        b = KeyBalance(64, .5, offset-1, offset-4)
        return fit_grand_balance(source, [a, b, b, KeyBalance(64, .5, 50., 50.)], strength=1.)
    result = fitted(0.)
    assert result == fitted(5.)
    assert result.stereo_width == .82 and result.damper_model == "graded"
    assert build_instrument(result.to_spec()) == result
    gain, points = result.correction(60, .4)
    assert gain == 1.
    assert points[0] == (0., 1.)
    assert points[1][1] == pytest.approx(10**.1)
    with pytest.raises(ValueError, match="different keys"):
        fit_grand_balance(source, [KeyBalance(60, .7, 0., 0.)])
