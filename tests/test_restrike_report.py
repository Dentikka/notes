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


@pytest.mark.parametrize("size", [14, 28])
def test_initial_offset_is_local_in_adjacent_differences(report, size):
    row = case(size)
    if size == 28:
        row["both"]["level"] = [5., -4.] * 14
    expected = report.errors(row, "level") / 14
    np.testing.assert_allclose(report.errors(row, "adjacent"), expected)
    groups = report.summarize([row], {"case": {"compromised": True}})
    assert groups["all"] == groups["first_compromised"]
    assert "first_reliable" not in groups


def test_weak_initial_window_and_next_stroke_exclusion(report):
    t = 22050
    levels = np.full(44100, -80.)
    levels[t + 2600:t + 6000] = -21.
    missed = report.first_window(levels, t, t + 9000, "RE")
    assert missed["late"] and missed["weak"] and missed["compromised"]
    assert missed["peak_minus_anchor_db"] == 59.
    levels[t + 350:t + 2200] = -42.
    clear = report.first_window(levels, t, t + 2500, "TR1")
    assert not clear["compromised"] and clear["peak_minus_anchor_db"] == 0.
    with pytest.raises(ValueError):
        report.first_window(levels, 100, t, "RE")


def test_reset_clock_preserves_every_hit_and_flags_late_first(report):
    audit = importlib.import_module("hammer_reset_audit")
    notes = [SimpleNamespace(pitch=69, onset=.5 + .18*i, key_offset=.6 + .18*i, velocity=29) for i in range(15)]
    seq = SimpleNamespace(notes=notes)
    y = np.zeros((2, 4*report.SR))
    for i, n in enumerate(notes):
        j = round(report.SR*n.onset) + (2700 if not i else 0)
        y[:, j:j+3000] = np.sin(np.arange(3000)*2*np.pi*440/report.SR)
    check, result = audit.profile(y, seq)
    assert check["compromised"]
    assert len(result["adjacent"]) == 14 and len(result["peak"]) == 15
    assert result["level"].mean() > 40 and abs(result["peak"]).max() < 1.
    with pytest.raises(ValueError, match="Truncated"):
        audit.profile(y[:, :round(notes[-1].onset*report.SR)], seq)


@pytest.mark.parametrize("interval", [1, 2])
def test_trill_has_separate_level_baselines(report, interval):
    audit = importlib.import_module("hammer_reset_audit")
    notes = [SimpleNamespace(pitch=64 + interval*(i%2), onset=.5 + .08*i,
                             key_offset=.59 + .08*i, velocity=32) for i in range(30)]
    seq = SimpleNamespace(notes=notes)
    assert audit.affected(seq) == 28
    wave = np.zeros((2, 4*report.SR))
    for i, n in enumerate(notes):
        j = round(report.SR*n.onset)
        wave[:, j:j+2200] = (.1 if i%2 else .8)*np.sin(np.arange(2200)*2*np.pi*440/report.SR)
    _, stats = audit.profile(wave, seq, f"TR{interval}")
    assert stats['peak'].shape == (30,) and stats['adjacent_peak'].shape == (28,)
    assert np.max(abs(stats['adjacent_peak'][:-2])) < .1
    notes[3].pitch = 60
    with pytest.raises(ValueError, match="alternating"):
        audit.profile(wave, seq, f"TR{interval}")
