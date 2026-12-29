import numpy as np
import pytest
from notes import Piano
from notes.ears import KeyBalance, fit_grand_balance, fit_grand_chords, grand_chord, key_balance
from notes.engine import build_instrument


def test_relative_chord_fit_is_invariant_to_recording_level_and_pitch_order():
    sr = 24000
    t = np.arange(sr)/sr
    keys = [60, 64, 67, 70]
    tones = np.sin(2*np.pi*440*np.exp2((np.array(keys)[:, None]-69)/12.)*t)
    desired = np.array([4., -3., -2., 1.])
    takes = []
    for selection in ([0, 1, 2], [1, 2, 3], [3, 0, 1]):
        ref = 10.**(desired[selection]/20.)@tones[selection]
        syn = tones[selection].sum(0)
        pitches = [keys[i] for i in selection]
        take = grand_chord(ref, syn, sr, pitches, [.5]*3)
        np.testing.assert_allclose(take.corrections, desired[selection]-desired[selection].mean(), atol=.03)
        quieter = grand_chord(.015*ref, syn, sr, pitches, [.5]*3)
        np.testing.assert_allclose(take.corrections, quieter.corrections, atol=1e-8)
        takes.append(take)
    tuned = fit_grand_chords(Piano.grand(), takes)
    assert build_instrument(tuned.to_spec()) == tuned
    actual = []
    for key in keys:
        gain, curve = tuned.correction(key, .5)
        actual.append(gain+20*np.log10(curve[-1][1]))
    np.testing.assert_allclose(actual, desired, atol=.6)
    for pitches in ([60, 62], [60, 72], [60, 60]):
        with pytest.raises(ValueError, match="distinct"):
            grand_chord(ref, syn, sr, pitches, [.5]*2)
    with pytest.raises(ValueError, match="silent"):
        grand_chord(ref*0, syn, sr, [60, 65], [.5]*2)
    with pytest.raises(ValueError, match="three"):
        fit_grand_chords(Piano.grand(), takes[:2])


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
