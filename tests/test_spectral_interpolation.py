from dataclasses import replace

import numpy as np
import pytest
from notes import SpectralProfile


def test_interpolation_preserves_endpoints_and_mixes_powers_not_carriers():
    left = SpectralProfile(times=(0., .01, 1.), amplitudes=((0., .1, .1),))
    right = replace(left, pitch=81., reference_hz=880., amplitudes=((0., .3, .3),))
    assert left.interpolate(right, 0) is left
    assert left.interpolate(right, 1) is right
    middle = left.interpolate(right, .5)
    assert middle.pitch == 75
    assert middle.reference_hz == pytest.approx(np.sqrt(440*880))
    assert np.interp(.2, middle.times, middle.amplitudes[0]) == pytest.approx(np.sqrt(.05))
    assert len(middle.times) <= 16
    assert SpectralProfile.from_dict(middle.to_dict()) == middle


def test_interpolation_rejects_mismatched_component_basis():
    left = SpectralProfile()
    with pytest.raises(ValueError):
        left.interpolate(replace(left, ratios=(2.,)), .5)
    with pytest.raises(ValueError):
        left.interpolate(left, 1.1)


def test_shape_decay_interpolates_log_decay_rate_and_preserves_other_factors():
    grid = (0., .008, .02, .05, .1, .2, .4, .8, 1.2, 1.6, 2., 2.4, 2.8, 3.2, 3.6, 4.)
    left = SpectralProfile(times=grid, amplitudes=(tuple(.1*np.exp(-np.array(grid))),))
    right = replace(left, amplitudes=(tuple(.3*np.exp(-3*np.array(grid))),))
    shape = left.interpolate(right, .5, amplitude_policy='shape_decay')
    power = left.interpolate(right, .5)
    a = np.interp(.4, shape.times, shape.amplitudes[0])
    b = np.interp(.8, shape.times, shape.amplitudes[0])
    assert b/a == pytest.approx(np.exp(-2*.4))
    assert shape.times == power.times and shape.ratios == power.ratios and shape.noise_rms == power.noise_rms
    assert power == left.interpolate(right, .5, amplitude_policy='power')
    assert left.interpolate(right, 0, amplitude_policy='shape_decay') is left
