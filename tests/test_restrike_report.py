import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    return importlib.import_module("restrike_report")


def case(count=14):
    zero = np.zeros(count)
    item = dict(group="RE" if count == 14 else "TR1", key=57, name="case", mic="Cl", velocity=65, pedal=False)
    for name, val in zip(
        ["measured", "independent", "contact", "prepared", "both"], [0.0, 4.0, 3.0, 2.0, 1.0], strict=True
    ):
        item[name] = {k: (zero + val).tolist() for k in ("gap", "level", "colour")}
    return item


def test_comparison_per_exercise_and_paired_key_resampling(report):
    first = case()
    second = case()
    second["name"] = "other"
    second["both"]["gap"] = [3.0] * 14
    r = report.summarize([first, second])["all"]
    assert (r["n"], r["keys"]) == (2, 1)
    assert r["gap"]["means_db"] == [4.0, 3.0, 2.0, 2.0]
    assert r["gap"]["interval_db"] == [2.0, 2.0]
    assert r["gap"]["wins"] == 2
    assert r["gap"]["worst"][0]["file"] == "other"


@pytest.mark.parametrize("count", [14, 28])
def test_median_measure_includes_initial_strike_of_each_key(report, count):
    item = case(count)
    if count == 28:
        item["both"]["level"] = [1.0, -3.0] * 14
    err = report.errors(item, "centred")
    np.testing.assert_allclose(err, [4.0 / 15, 3.0 / 15, 2.0 / 15, (1.0 if count == 14 else 2.0) / 15])


@pytest.mark.parametrize("bad", [[1.0] * 13, [np.nan] * 14])
def test_do_not_silently_drop_malformed_series(report, bad):
    item = case()
    item["measured"]["level"] = bad
    with pytest.raises(ValueError, match="Bad level"):
        report.summarize([item])


def test_windowed_analysis_of_fast_trills_matches_after_scaling(report):
    audit = importlib.import_module("restrike_audit")
    notes = [
        SimpleNamespace(pitch=69 + j % 2, onset=0.5 + 0.032 * j, velocity=87, key_offset=0.515 + 0.032 * j)
        for j in range(30)
    ]
    seq = SimpleNamespace(notes=notes)
    y = np.random.default_rng(411).normal(size=(2, 2 * report.SR))
    before = audit.observations(y, seq, 2)
    after = audit.observations(0.3 * y, seq, 2)
    for field in ("gap", "level", "colour"):
        assert len(before[field]) == 28
        np.testing.assert_allclose(before[field], after[field], atol=1.0e-10)
