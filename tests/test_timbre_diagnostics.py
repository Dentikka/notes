import numpy as np
import pytest
from notes.ears import diagnose_timbre, timbre_signature


def tone(freq=440, rate=24000):
    t = np.arange(rate * 3 // 5) / rate
    return np.sin(2 * np.pi * freq * t)


def test_gain_polarity_and_aligned_delay():
    x = tone()
    a = timbre_signature(x, 24000)
    b = timbre_signature(np.pad(0.03 * np.stack([x, -x]), ((0, 0), (2400, 0))), 24000)
    assert a == pytest.approx(b, abs=1.0e-7)
    assert a["body/120-500"] > -0.01
    assert a["body/2000-5000"] == -35
    assert timbre_signature(x, 24000, local=True)["body/2000-5000"] == -50
    assert a["crest"] == pytest.approx(3.01, abs=0.01)


def test_transfer_with_reversed_holdout_and_abstention():
    a = tone(300)
    b = a.copy()
    b[6000:] *= 0.5
    x, y = (timbre_signature(u, 24000, local=True) for u in (a, b))
    quiet = b.copy()
    quiet[6000:] *= .001
    assert timbre_signature(quiet, 24000)["tail/120-500"] == -35
    fit = {str(i): (x, y) for i in range(4)}
    held = {"match": (x, y), "reverse": (y, x), "neutral": (x, x)}
    result = diagnose_timbre(fit, held)
    assert result.feature == "tail/body"
    assert result.fit_db == pytest.approx(-6.02, abs=0.01)
    assert result.held_db == pytest.approx(0.0)
    assert (result.confirmed, result.reversed, result.inconclusive) == (1, 1, 1)
    fit.update({"0": (y, x), "1": (x, x)})
    assert diagnose_timbre(fit, held).feature is None


def test_holdout_does_not_choose_the_feature():
    ref = {"low": 0.0, "high": 0.0}
    fit = {str(i): (ref, {"low": -3.0, "high": 20.0 if i else -1.0}) for i in range(4)}
    held = {"novel": (ref, {"low": 1.0, "high": 20.0})}
    result = diagnose_timbre(fit, held)
    assert result.feature == "low" and result.reversed == 1
    for bad in (fit, {}, {"x": (ref, {"high": 1.0})}, {"x": (ref, {"low": np.nan, "high": 1.0})}):
        with pytest.raises(ValueError):
            diagnose_timbre(fit, bad)
    with pytest.raises(ValueError):
        diagnose_timbre(fit, held, margin_db=0.0)


def test_invalid_or_short_audio():
    for x in (tone()[:8000], np.zeros(24000), tone().astype(int), tone() * np.nan, np.ones((48000, 1))):
        with pytest.raises(ValueError):
            timbre_signature(x, 24000)
