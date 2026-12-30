from dataclasses import replace

import numpy as np
import pytest
from notes import Cello, Violin
from notes.ears import fit_bow_balance
from notes.engine import RenderContext, Voice, build_instrument


def test_balance_independent_levels_and_repeats():
    dry = np.array([0., -5., -8., -16., -70.])
    ref = dry + [0., 0., 0., 8., 15.]
    keys = [57, 59, 61, 61, 61]
    target = np.stack([ref, ref, dry, dry, dry])
    gains = fit_bow_balance(keys, target, [dry]*5)
    assert 5 < gains[3] < 8 and gains[-1] == 0.
    scaled = fit_bow_balance(keys, target + np.arange(5)[:, None], [dry-14.]*5)
    np.testing.assert_allclose(scaled, gains)
    with pytest.raises(ValueError):
        fit_bow_balance([57]*5, target, [dry]*5)
    with pytest.raises(ValueError):
        fit_bow_balance(keys, target, [dry*np.nan]*5)


@pytest.mark.parametrize('model', [Cello.sostenuto, Violin.chamber])
def test_balance_on_render(model):
    g = model(vibrato=0., bow_noise=0.)
    assert 'bow_balance' not in g.to_spec()
    for bad in ([True], [np.nan], [13.], [1.]*28, 'loud'):
        with pytest.raises(ValueError, match='bow_balance'):
            replace(g, bow_balance=bad)
    adjusted = replace(g, bow_balance=[0., 0., 0., 6.])
    assert build_instrument(adjusted.to_spec()) == adjusted

    def spectrum(inst):
        y = inst.voice(Voice(440., 69, 1., .7, {}), RenderContext(24000, 60.), np.random.default_rng(42))
        data = y[9600:21600]
        return abs(np.fft.rfft(data*np.hanning(len(data)))), np.linalg.norm(data)

    a, left = spectrum(g)
    b, right = spectrum(adjusted)
    ratio = (b[880]/b[220])/(a[880]/a[220])
    assert 20*np.log10(ratio) == pytest.approx(6., abs=.3)
    assert abs(20*np.log10(left/right)) < .4
