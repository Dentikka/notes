from dataclasses import replace

import numpy as np
import pytest
from notes import Cello, Violin
from notes.ears import fit_bow_balance, fit_bow_body, fit_bow_rolloff, select_bow_body
from notes.engine import RenderContext, Voice, build_instrument


def test_rolloff_ignores_gain_sparse_treble_and_repeated_outliers():
    keys = np.array([62, 64, 66, 68, 68, 68, 68])
    hz = 440.*np.exp2((keys[:, None]-69)/12.)*np.arange(1, 17)
    dry = np.broadcast_to(-2.*np.arange(16), hz.shape)
    ref = dry - 8.*np.clip(np.log2(hz/3000.), 0., 1.)
    ref[3:] = dry[3:]
    curve = fit_bow_rolloff(keys, ref+keys[:, None], dry)
    assert curve[1][1] == pytest.approx(-8.)
    assert Cello.sostenuto(body_curve=curve).body_curve == curve
    assert fit_bow_rolloff(keys, dry, ref) == ()
    assert fit_bow_rolloff(keys, ref[:, :5], dry[:, :5]) == ()
    with pytest.raises(ValueError, match="corner_hz"):
        fit_bow_rolloff(keys, ref, dry, corner_hz=np.nan)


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


def test_body_selection_excludes_repeated_pitches(monkeypatch):
    from notes.ears import vibrato

    calls = []

    def observe(keys, ref, dry):
        calls.append(tuple(keys))
        return fit_bow_body(keys, ref, dry)

    monkeypatch.setattr(vibrato, "fit_bow_body", observe)
    keys = np.repeat(np.arange(45, 70), 2)
    hz = 440*np.exp2((keys[:, None]-69)/12.)*np.arange(1, 13)
    target = 8.*np.exp(-np.log2(hz/880.)**2/.09)
    dry = np.zeros_like(target)
    result = select_bow_body(keys, target, dry)
    assert result.pitches == 25 and result.strength > 0.
    assert result.errors_db[-1] < result.errors_db[0]
    assert calls[1:] == [tuple(keys[keys != pitch]) for pitch in np.unique(keys)]
    assert Violin.chamber(body_curve=result.body_curve).body_curve
    none = select_bow_body(keys, dry, dry)
    assert not none.body_curve and none.strength == 0.
    with pytest.raises(ValueError, match="four distinct"):
        select_bow_body(keys[:6], target[:6], dry[:6])


def test_body_curve_pools_frequencies_and_ignores_recording_gain():
    keys = np.arange(45, 70)
    hz = 440*np.exp2((keys[:, None]-69)/12.)*np.arange(1, 13)
    target = 8.*np.exp(-np.log2(hz/880.)**2/.09)
    dry = np.zeros_like(target)
    curve = fit_bow_body(keys, target, dry)
    np.testing.assert_allclose(curve, fit_bow_body(keys, target+keys[:, None], dry-12.), atol=1.e-10)
    f, db = np.asarray(curve).T
    assert 800 < f[db.argmax()] < 960 and db.max() > 4.
    with pytest.raises(ValueError):
        fit_bow_body(keys[:2], target[:2], dry[:2])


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
    assert 'body_curve' not in g.to_spec()
    for bad in ([(440, 2.)], [(440, 0), (440, 0)], [(1, 0), (2, np.nan), (3, 0)]):
        with pytest.raises(ValueError, match='body_curve'):
            replace(g, body_curve=bad)
    shaped = replace(g, body_curve=[(1300, 0), (1760, 6), (2100, 0)])
    assert build_instrument(shaped.to_spec()) == shaped
    c, power = spectrum(shaped)
    assert 20*np.log10((c[880]/c[220])/(a[880]/a[220])) == pytest.approx(6., abs=.3)
    assert abs(20*np.log10(left/power)) < .4
