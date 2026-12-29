import numpy as np
import pytest
from notes.ears import fit_strum_balance
from notes.ears.chord_colour import flatwound_preview
from notes.ears.string_onsets import StringOnsets

SHAPE = (None, None, 0, 2, 1, 1)


def test_separated_previews_reconstruct_upstroke():
    gesture = StringOnsets("up", ((1, 0), (2, 25), (3, 60), (4, 95)), 1.)
    sr = 24000
    a, b = [flatwound_preview(SHAPE, gesture, v, sr, separate=True) for v in (0., 1.)]
    x = flatwound_preview(SHAPE, gesture, 0., sr)
    np.testing.assert_allclose(a.sum(0)[:14400], x[:14400], atol=1.e-7)
    ref = flatwound_preview(SHAPE, gesture, .7, sr, string_gain_db=(0., 0., -5., 2., 3., 1.))
    result = fit_strum_balance(np.pad(-.2*ref, (sr//10, 0)), a, b, sr, SHAPE)
    assert result.string_gain_db[:2] == (0., 0.)
    assert result.string_gain_db[2] < -1.
    assert result.string_gain_db[4] > 0.
    assert 0. <= result.flatwound_bloom <= 1.
    replay = flatwound_preview(SHAPE, gesture, result.flatwound_bloom, sr, string_gain_db=result.string_gain_db)
    def distance(u):
        return np.linalg.norm(u[:14400]/np.linalg.norm(u[:14400])-ref[:14400]/np.linalg.norm(ref[:14400]))
    assert distance(replay) < distance(x)


def test_balance_requires_sustained_mono_and_aligned_stems():
    x = np.ones(8000)
    a = np.ones((4, 8000))
    for ref, dry, bright in [(x*0, a, a), (x, a, a*0), (x[None], a, a), (x, a[:3], a),
                             (x, a, a*np.nan), (x[:3000], a, a), (np.r_[x[:5000]*0, x[:3000]], a, a)]:
        with pytest.raises(ValueError):
            fit_strum_balance(ref, dry, bright, 8000, SHAPE)
    with pytest.raises(ValueError):
        fit_strum_balance(x, a, a, 8000, (None, None, 5, 0, 1, 1))
