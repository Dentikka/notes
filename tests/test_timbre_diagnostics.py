import numpy as np
import pytest
from notes.ears import (
    diagnose_timbre,
    paired_timbre_change,
    paired_timbre_test,
    timbre_contrast,
    timbre_onset,
    timbre_signature,
)


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_contrast_preserves_reference_gain_and_channel_polarity(sr):
    t = np.arange(sr)/sr
    hum = .04*np.sin(2*np.pi*60*t)
    tone = hum + .1*np.sin(2*np.pi*880*t)
    start = sr//8
    x = np.pad(tone, (start, 0))
    a = timbre_contrast(x, hum, sr, onset_sample=start)
    assert len(a) == 15 and set(a) <= set(timbre_signature(tone, sr))
    assert abs(a["attack/30-120"]) < .1 and a["body/500-2000"] > 40.
    b = timbre_contrast(.15*np.stack([x, -x]), .15*np.stack([hum, -hum]), sr, onset_sample=start)
    np.testing.assert_allclose(list(a.values()), list(b.values()), atol=.1)
    for bad in (hum[:100], hum*0., np.stack([hum, hum]), hum*np.nan):
        with pytest.raises(ValueError):
            timbre_contrast(x, bad, sr)


def test_background_cannot_choose_a_feature_or_vote_on_held_notes():
    pair = ({"hum": -12., "tone": -5.}, {"hum": -32., "tone": -2.})
    fit = dict.fromkeys("abcd", pair)
    held = dict.fromkeys("ef", pair)
    assert diagnose_timbre(fit, held).feature == "hum"
    levels = {k: {"hum": 2., "tone": 20.} for k in "abcdef"}
    levels["f"]["tone"] = 0.
    result = diagnose_timbre(fit, held, contrast=levels)
    assert result.feature == "tone" and result.confirmed == 1 and result.inconclusive == 1
    levels["a"]["tone"] = levels["b"]["tone"] = 0.
    assert diagnose_timbre(fit, held, contrast=levels).feature is None
    with pytest.raises(ValueError, match="missing reference"):
        diagnose_timbre(fit, held, contrast={})


def test_clean_onset_ignores_amplified_noise_without_realigning_wet_channel():
    sr = 24000
    t = np.arange(sr//2)/sr
    tone = np.sin(2*np.pi*440*t)
    dry = np.r_[np.zeros(2400), tone]
    wet = np.r_[np.full(2400, .4), tone]
    start = timbre_onset(np.stack((dry, -dry)), sr, fraction=.12)
    assert start == 2400 and timbre_onset(wet, sr) == 0
    expected = timbre_signature(tone, sr)
    assert timbre_signature(wet, sr) != expected
    assert timbre_signature(wet, sr, onset_sample=start) == expected
    delayed = np.r_[np.zeros(480), tone]
    assert timbre_signature(delayed, sr, onset_sample=0) != timbre_signature(delayed, sr)
    for bad in (True, -1, 1.2, 2401, len(wet)):
        with pytest.raises(ValueError):
            timbre_signature(wet, sr, onset_sample=bad)


def test_grouped_change_resamples_whole_pitches_and_pairs():
    a, b, c = ({"low": x, "high": 0.} for x in (0., 4., 2.))
    rows = [(a, b, c)]*4 + [(a, c, b)]
    result = paired_timbre_change(rows, range(5), draws=513)
    assert result == paired_timbre_change(rows+rows[-1:]*6, [0, 1, 2, 3]+[4]*7, draws=513)
    assert result.before_db == pytest.approx(1.8)
    assert result.after_db == pytest.approx(1.2)
    assert result.change_db == pytest.approx(-.6)
    assert result.feature_changes == {"low": -1.2, "high": 0.}
    assert result.improved == 4 and result.groups == 5
    fixed = paired_timbre_change([(a, b, a)]*4, range(4))
    assert fixed.interval_db == (-2., -2.)
    assert fixed.identified_before == 1. and fixed.identified_after == .5
    for bad in [(a, b, {}), (a, b, {"low": np.nan, "high": 0.})]:
        with pytest.raises(ValueError):
            paired_timbre_change(rows + [bad], range(6))


def test_paired_decision_holds_out_all_repeats_and_gives_each_group_one_vote():
    a = {"high": 0., "low": 0.}
    positive = (a, {"high": 3., "low": 1.})
    negative = (positive[1], a)
    test = paired_timbre_test([positive]*4+[negative]*10, [60, 62, 64, 65]+[67]*10)
    assert (test.correct, test.reversed, test.ties) == (4, 10, 0)
    assert test.cues == ("high",)*14
    assert test.scores[:4] == pytest.approx((np.sqrt(10.),)*4)
    assert test.scores[4:] == pytest.approx((-np.sqrt(10.),)*10)
    # No direction can be learned when the differing pair is held out.
    neutral = paired_timbre_test([(a, a)]*3+[positive], range(4))
    assert neutral.ties == 4 and neutral.cues[-1] is None


def test_paired_invalid_inputs():
    pair = ({"x": 1.}, {"x": 2.})
    for bad in (({}, {}), ({"y": 2.}, {"x": 1.}), ({"x": np.inf}, {"x": 2.})):
        with pytest.raises(ValueError):
            paired_timbre_test([pair]*4+[bad], range(5))
    for groups in ([1, 2, 2, 3], [1, 2, 3, 4, 5]):
        with pytest.raises(ValueError):
            paired_timbre_test([pair]*4, groups)
    with pytest.raises(ValueError):
        paired_timbre_test([pair]*4, range(4), floor_db=0.)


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
