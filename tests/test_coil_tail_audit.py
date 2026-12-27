import importlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
from notes import CoilResponse


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'tools'))
    return importlib.import_module('coil_tail_audit')


@pytest.mark.parametrize(('hz', 'band'), [(375., 0), (975., 1), (1560., 2), (2775., 3)])
def test_track_recovers_decay_and_excludes_shared_lines(audit, hz, band):
    t = np.arange(3*audit.SR)/audit.SR
    x = .4*np.sin(2*np.pi*hz*t)*10**(-9.*t/20.)
    excluded = np.zeros(len(audit.FREQ), dtype=bool)
    y, n = audit.peak_energy(x, excluded)
    assert np.all(n[:, band] == 1) and n.sum() == 4
    assert y[-1, band]-y[0, band] == pytest.approx(-9.*2.1, abs=.01)
    np.testing.assert_allclose(audit.peak_energy(x*1.e-3, excluded)[0], y, atol=1e-8)
    excluded[round(hz/2.5)] = True
    assert not audit.peak_energy(x, excluded)[1].any()


def test_new_tone_and_dropout_are_not_sustained_peaks(audit):
    t = np.arange(3*audit.SR)/audit.SR
    a = .5*np.sin(2*np.pi*3000*t)
    b = .5*np.sin(2*np.pi*3700*t)
    x = np.where((t > .6) & (t < 1.3), b, a)
    _, n = audit.peak_energy(x, np.zeros(len(audit.FREQ), dtype=bool))
    assert n[0, 3] == 1 and not n[1:].any()


def test_validation_rejects_repeated_pitch_or_audio(audit):
    a = dict(Clean={'sha256': 'first'}, pitch=40, string=6, fret=0)
    b = dict(Clean={'sha256': 'second'}, pitch=41, string=6, fret=1)
    settings = {'split': {'response': asdict(CoilResponse.preset('fsbs'))}, 'calibration': ['first']}
    audit.validate([a], [b], settings, 'fsbs')
    with pytest.raises(ValueError, match='disjoint'):
        audit.validate([a], [dict(b, pitch=40, fret=0)], settings, 'fsbs')
    with pytest.raises(ValueError, match='distinct'):
        audit.validate([a], [dict(b, Clean=a['Clean'])], settings, 'fsbs')
