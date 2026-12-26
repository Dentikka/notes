import numpy as np
import pytest
from notes.ears.bow_transition import bow_transition

SR = 24000


@pytest.mark.parametrize('first,second', [(57, 62), (76, 69)])
def test_known_ramp_and_level_dip(first, second):
    t = np.arange(SR)/SR
    pitch = first+(second-first)*np.clip((t-.41)/.18, 0, 1)
    phase = 2*np.pi*np.cumsum(440*2**((pitch-69)/12))/SR
    x = (np.sin(phase)+.35*np.sin(2*phase))*(1-.5*np.exp(-((t-.5)/.04)**2))
    for level in [1., .02]:
        r = bow_transition(level*x, SR, first, second, start=.35, end=.7)
        assert r.center == pytest.approx(.5, abs=.005)
        assert r.width == pytest.approx(.126, abs=.007)
        assert r.dip_db == pytest.approx(6., abs=.8)


def test_unpitched_and_mislabeled_flanks_fail():
    for wave in [np.zeros(SR), np.random.default_rng(42).normal(size=SR),
                 np.sin(2*np.pi*220*np.arange(SR)/SR)]:
        with pytest.raises(ValueError, match='unsupported'):
            bow_transition(wave, SR, 57, 62, start=.4, end=.6)
