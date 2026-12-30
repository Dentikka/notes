from dataclasses import replace

import numpy as np
import pytest
from notes import Cello, Violin
from notes.ears import fit_bow_phase
from notes.engine import RenderContext, Voice, build_instrument
from notes.engine.bow_texture import rotate


def test_fit_phase_keeps_identical_takes_and_ignores_polarity():
    sr = 16000
    t = np.arange(sr//2)/sr
    pairs = []
    for key in (69, 72, 76, 80, 83):
        p = 2*np.pi*440*2**((key-69)/12)*t
        x = np.sin(p)+.7*np.sin(2*p)+.55*np.sin(3*p)
        y = rotate(x, sr, (1700., .0011))
        pairs.append((key, -2.*y, x))
    assert fit_bow_phase(pairs, sr) == (1700., .0011)
    assert fit_bow_phase([(k, x, x) for k, _, x in pairs], sr) == ()
    with pytest.raises(ValueError):
        fit_bow_phase(pairs[:3], sr)
    with pytest.raises(ValueError):
        fit_bow_phase([(70, t, t*0.)], sr)


@pytest.mark.parametrize("model", [Violin.chamber(), Cello.arco()])
def test_phase_roundtrip_spectral_neutrality_and_tail(model):
    assert "body_phase" not in model.to_spec()
    tuned = replace(model, body_phase=[1700, .0011])
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in ([100., 0.], [np.nan, .001], [True, .001], [1.], [9500., .01]):
        with pytest.raises(ValueError, match="body_phase"):
            replace(model, body_phase=bad)
    ctx = RenderContext(24000, 60.)
    v = Voice(440., 69, .6, .65, {})
    a, b = [m.voice(v, ctx, np.random.default_rng(42)) for m in (model, tuned)]
    assert b[-1] == 0. and not np.array_equal(a, b)
    assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(b), rel=1e-4)
    impulse = np.zeros(12000)
    impulse[0] = 1.
    np.testing.assert_allclose(abs(np.fft.rfft(rotate(impulse, 24000, tuned.body_phase))), 1., atol=1e-10)
