import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("two_stage_audit")


def test_pooled_bootstrap_and_diagnostic_positions(audit):
    rows = []
    for fret in range(3):
        q = dict(string=6, fret=fret, pitch=40 + fret)
        for j, k in enumerate(("D030", "D050", "D100")):
            q[k] = dict(
                dry={"spectrum": fret + j * 2.0, "edge_bias": -2.0},
                extended={"spectrum": fret + 0.5, "edge_bias": -1.0},
            )
        rows.append(q)
    result = audit.diagnose(rows)["rodent/dry/extended"]
    assert result["notes"] == 3 and len(result["settings"]) == 3
    a = result["scores"]["spectrum"]
    assert a["means"] == [3.0, 1.5]
    assert a["interval"] == [1.5, 1.5] and a["wins"] == 3
    assert a["largest_errors"][0]["fret"] == 2
    assert "edge_bias" not in result["scores"]
    with pytest.raises(ValueError):
        audit.diagnose(rows + rows)
    rows[0]["D050"]["dry"]["spectrum"] = np.nan
    with pytest.raises(ValueError):
        audit.diagnose(rows)


def test_off_harmonic_meter_separates_hum_and_open_wires(audit):
    t = np.arange(audit.au.SIZE) / 48000.0
    x = np.sin(2 * np.pi * 440 * t)
    signals = np.array([x, x + 0.003 * np.sin(2 * np.pi * 150 * t), x + 0.003 * np.sin(2 * np.pi * 110 * t)])
    q = audit.gaps(signals, np.full(3, 69))
    # Hann sidelobes outside the excluded bins leave some line energy.
    # Measure rejection relative to an equal 110 Hz tone, not in dB
    # relative to the digital floor of a pure sine.
    np.testing.assert_array_equal(q[0], [-90.0, -90.0])
    np.testing.assert_allclose(q[2], 20*np.log10(.003), atol=.05)
    assert np.all(q[2] > q[1] + 35.0)
    np.testing.assert_allclose(q, audit.gaps(0.1 * signals, np.full(3, 69)), atol=0.00001)


def test_reference_input_does_not_enter_synth(audit):
    a = audit.sources(np.array([8, 62, 111]), False, 411)
    b = audit.sources(np.array([111]), False, 411)
    for name in a:
        np.testing.assert_array_equal(a[name][-1], b[name][0])
        assert a[name].shape == (3, 25440)
        assert not np.any(a[name][:, :1920])
    assert np.std(a["extended"] - a["strong"]) > 1.0e-6
