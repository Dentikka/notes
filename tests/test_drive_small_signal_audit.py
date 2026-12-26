import runpy
from pathlib import Path

import numpy as np
import pytest
from notes.engine import RenderContext
from notes.engine.effects.tone import Drive, Filter


def insert_function(monkeypatch):
    examples = Path(__file__).parents[1]/'examples'
    monkeypatch.syspath_prepend(str(examples))
    return runpy.run_path(str(examples/'spectral_transfer.py'))['insert_audio']


@pytest.mark.parametrize('mix', [0., .35, 1.])
def test_small_signal_control_matches_actual_drive_derivative_and_keeps_default(monkeypatch, mix):
    insert = insert_function(monkeypatch)
    ctx = RenderContext(22050, 60)
    x = np.random.default_rng(42).normal(size=(2, 4000))*.2
    effect = Drive(amount=.1, tone=4000., mix=mix)
    np.testing.assert_array_equal(insert(effect, x, ctx), effect.process(x, ctx).mean(0))
    tangent = insert(effect, x, ctx, 'small_signal')
    epsilon = 1e-5
    measured = effect.process(epsilon*x, ctx).mean(0)/epsilon
    np.testing.assert_allclose(tangent, measured, atol=1e-9, rtol=1e-9)
    if mix:
        assert not np.array_equal(tangent, effect.process(x, ctx).mean(0))


def test_other_inserts_unchanged_and_unknown_control_rejected(monkeypatch):
    insert = insert_function(monkeypatch)
    ctx = RenderContext(8000, 60)
    x = np.random.default_rng(42).normal(size=4000)*.2
    effect = Filter(cutoff=1000.)
    np.testing.assert_array_equal(insert(effect, x, ctx, 'small_signal'), effect.process(x[None], ctx).mean(0))
    with pytest.raises(ValueError, match='drive_control'):
        insert(effect, x, ctx, 'bypass')
