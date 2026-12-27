import runpy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def label_tool(monkeypatch):
    folder = Path(__file__).parents[1] / "tools"
    monkeypatch.syspath_prepend(str(folder))
    return runpy.run_path(str(folder / "bass_label_audit.py"))


def test_separated_notes_with_different_pitches(label_tool):
    sr = 44100
    t = np.arange(sr) / sr
    x = np.zeros(sr * 3)
    for start, hz in ((sr // 10, 110.0), (sr * 3 // 2, 110.0 * 2 ** (1 / 12))):
        x[start : start + sr] = np.sin(2 * np.pi * hz * t) * np.exp(-3.0 * t)
    result = label_tool["scan"](x, 45)
    assert [r["semitones"] for r in result] == [0, 1]
    assert [r["start_sample"] / sr for r in result] == pytest.approx([0.1, 1.5], abs=0.012)


def test_lone_click_and_quiet_tail_are_not_new_strikes(label_tool):
    sr = 44100
    t = np.arange(2 * sr) / sr
    x = np.sin(2 * np.pi * 98 * t) * np.exp(-3.0 * t)
    x[sr : sr + 97] += 0.6
    x[int(1.3 * sr) :] += np.sin(2 * np.pi * 104 * t[: len(t) - int(1.3 * sr)]) * 0.04
    assert label_tool["attack_locations"](x) == [0]
    assert label_tool["scan"](np.zeros(sr), 43) == []
    with pytest.raises(ValueError, match="repeated"):
        label_tool["survey"]([dict(sha256="a")] * 2)


def test_sustained_entry_over_background_only_used_as_fallback(label_tool):
    p = np.full(44100, 0.18)
    p[8820:17640] = 0.5
    find = label_tool["attack_locations"]
    # A quiet lead-in below the trigger avoids declaring an onset at zero.
    p[17640:] = 0.0
    p[8820:9261] = 0.69
    assert find(p) == [8820]
    p[26460:35280] = 1.0
    assert find(p) == [26460]
