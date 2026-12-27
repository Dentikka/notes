import importlib
from pathlib import Path

import numpy as np
import pytest
from notes.ears import measure_bow_texture


@pytest.mark.parametrize("rate", [22050, 24000, 44100, 48000, 96000])
def test_bow_texture_measures_frequency_without_using_level(rate):
    t = np.arange(rate) / rate
    cents = 10.0 * np.sin(2 * np.pi * 4 * t)
    phase = 2.0 * np.pi * np.cumsum(440.0 * np.exp2(cents / 1200.0)) / rate
    y = (np.sin(phase) + 0.3 * np.sin(2 * phase)) * 10 ** (np.sin(4 * np.pi * t) / 20.0)
    z = measure_bow_texture(y, rate, 69)
    q = measure_bow_texture(y * 0.1, rate, 69)
    assert q.rms_db == pytest.approx(z.rms_db - 20.0, abs=0.001)
    assert 5.5 < z.pitch[0] < 8.0
    assert 0.53 < z.level[0] < 0.86
    assert z.pitch[1] < z.pitch[2]
    assert z.partials_db[1] - z.partials_db[0] == pytest.approx(20.0 * np.log10(0.3), abs=0.12)
    np.testing.assert_allclose(z.pitch, q.pitch, rtol=1.0e-6)
    assert z.movement_db[2] is None


def test_stable_note_and_unsupported_channels():
    t = np.arange(24000) / 24000.0
    x = np.sin(2 * np.pi * 440 * t)
    f = measure_bow_texture(x, 24000, 69)
    assert f.level[0] < 0.001 and f.pitch[0] < 0.02
    assert abs(f.offset_cents) < 0.1 and f.crest_db == pytest.approx(3.01, abs=0.05)
    for bad in (
        x * 0.0,
        np.stack([x, x]),
        x[:5000],
        np.full_like(x, np.inf),
        np.random.default_rng(42).standard_normal(len(t)),
    ):
        with pytest.raises(ValueError):
            measure_bow_texture(bad, 24000, 69)
    with pytest.raises(ValueError):
        measure_bow_texture(x, 8000, 69)
    with pytest.raises(ValueError):
        measure_bow_texture(x, 24000, True)


def test_paired_pitch_resampling_and_missing_data(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    mod = importlib.import_module("bow_texture_audit")
    rows = [
        dict(key=57, id=k, previous=dict(low=4.0, upper=None), full=dict(low=v, upper=None))
        for k, v in enumerate([3.0, 1.0])
    ]
    z = mod.summarize(rows, ["previous", "full"])
    assert z["low"]["pitches"] == 1 and z["low"]["means"] == [4.0, 2.0]
    assert z["low"]["ci"] == [2.0, 2.0] and z["low"]["wins"] == 2 and z["upper"] is None
