import numpy as np
import pytest
from notes.ears import keyboard_energy

SR = 16000
T = np.arange(2*SR)/SR


def keyboard(shift, a4=440.):
    return sum(np.sin(2*np.pi*a4*2**((m-69+shift)/12)*T) for m in range(48, 85))


def test_keyboard_contrast_distinguishes_detuned_receivers():
    dry = np.sin(2*np.pi*440*T)
    centered = dry+.004*keyboard(0.)
    a = keyboard_energy(centered, SR, 69)
    b = keyboard_energy(dry+.004*keyboard(.5), SR, 69)
    assert a.contrast_db > 15 and b.contrast_db < -12
    assert a.excess_db > b.excess_db+12
    assert 69 not in a.keys and 81 not in a.keys
    assert abs(keyboard_energy(.005*centered, SR, 69).center_db-a.center_db) < 1.e-6
    assert keyboard_energy(keyboard(0., 432.), SR, 69, a4=432.).contrast_db > 15


def test_silent_tail_has_bounded_metrics():
    short = np.sin(2*np.pi*330*T)*(T < .22)
    result = keyboard_energy(short, SR, 64, start=1.1)
    assert result.excess_db == result.center_db == -80. and result.contrast_db == 0.


def test_guards_lowest_keys_and_input():
    x = keyboard(0.)
    for k in range(21, 109):
        assert len(keyboard_energy(x, SR, k).keys) >= 3
    with pytest.raises(ValueError):
        keyboard_energy(x, SR, 108, end=2.1)
    with pytest.raises(ValueError):
        keyboard_energy(x, SR, 69, start=1.7)
    with pytest.raises(ValueError):
        keyboard_energy(x*0., SR, 69)
    with pytest.raises(ValueError):
        keyboard_energy(x[None], SR, 69)
