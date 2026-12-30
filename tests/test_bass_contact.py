import hashlib
import json
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import BassGuitar, Note, Song, Track, cat
from notes.engine import RenderContext, Voice, render_score
from notes.engine.bass import OPEN, STYLES
from notes.engine.bass_contact import impact
from notes.ir import Score
from scipy.io import wavfile

FIXED = BassGuitar.studio()
TRAVEL = BassGuitar.studio(strike_model="travel")


@pytest.mark.parametrize("rate", [24000, 44100])
def test_studio_stop_response(rate):
    from notes.engine import build_instrument
    from notes.engine.bass_motion import stop_envelope

    tuned = replace(TRAVEL, stop_response=1.)
    assert build_instrument(tuned.to_spec()) == tuned
    assert "stop_response" not in TRAVEL.to_spec()
    for bad in (True, np.nan, 1.01, -.01):
        with pytest.raises(ValueError, match="stop_response"):
            replace(TRAVEL, stop_response=bad)
    with pytest.raises(ValueError, match="stop_response"):
        BassGuitar(stop_response=1.)
    for mode in STYLES:
        note = Voice(110., 45, .25, .75, dict(string=2, technique=mode))
        a, b = [m.voice(note, RenderContext(rate, 60), np.random.default_rng(42)) for m in (TRAVEL, tuned)]
        if mode == "mute":
            np.testing.assert_array_equal(a, b)
            continue
        curve = stop_envelope(np.linspace(0., .2, 201), mode)
        assert curve[0] == 1 and curve[-1] == 0 and np.all(np.diff(curve) <= 0)
        np.testing.assert_allclose(a[:rate//4], b[:rate//4], atol=1.e-10)
        assert len(b) == round(rate*.45) and np.linalg.norm(b[len(a):]) > 0


def test_palm_attack_is_limited_to_muted_lower_strings():
    assert "palm_attack" not in TRAVEL.to_spec()
    with pytest.raises(ValueError, match="palm_attack"):
        replace(FIXED, palm_attack=1.)
    for bad in (-1., True, np.nan, 1.01):
        with pytest.raises(ValueError, match="palm_attack"):
            replace(TRAVEL, palm_attack=bad)
    model = replace(TRAVEL, palm_attack=1.)
    for wire, key in enumerate(OPEN, 1):
        opts = dict(string=wire, key=key+3, rate=24000)
        for extra in [dict(technique="finger"), dict(technique="mute", legato=True)]:
            np.testing.assert_array_equal(play(model, **opts, **extra), play(TRAVEL, **opts, **extra))
        a, b = [play(g, **opts, technique="mute") for g in (TRAVEL, model)]
        np.testing.assert_array_equal(b, play(model, **opts, palm_mute=True))
        np.testing.assert_array_equal(a[7200:], b[7200:])
        assert np.isfinite(b).all()
        assert np.array_equal(a, b) == (wire == 1)
    note = Note(36, .45, .68).param(string=3, technique="mute")
    score = Song(Track("bass", model)(note), sample_rate=24000, loudness=None).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


def play(inst=TRAVEL, key=35, rate=22050, time=0.37, seed=12, **params):
    v = Voice(440.0 * 2 ** ((key - 69) / 12.0), key, time, 0.75, params)
    return inst.voice(v, RenderContext(rate, 60), np.random.default_rng(seed))


@pytest.mark.parametrize("rate", [8000, 22050, 44100, 48000])
@pytest.mark.parametrize("style", list(STYLES))
def test_release_is_repeatable_and_bypassed_for_legato(style, rate):
    p = dict(technique=style, string=4, slide=-1.0, slide_time=0.04, rate=rate)
    a = play(**p)
    assert np.isfinite(a).all() and np.max(abs(a)) > 0.01
    np.testing.assert_array_equal(a, play(**p))
    assert not np.array_equal(a, play(**p, seed=3))
    assert not np.array_equal(a, play(FIXED, **p))
    np.testing.assert_array_equal(play(**p, legato=True), play(FIXED, **p, legato=True))
    assert not np.array_equal(a, play(**p, clank=0.0))


@pytest.mark.parametrize("wire", [1, 2, 3, 4])
def test_extreme_frets_and_short_chokes(wire):
    for fret in (0, 12, 24):
        p = dict(string=wire, key=OPEN[wire - 1] + fret)
        x = play(rate=8000, **p, palm_mute=True)
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(x, play(rate=8000, **p, technique="mute"))
        for m in STYLES:
            a = play(replace(TRAVEL, release=0.0), time=0.0005, **p, technique=m)
            assert np.isfinite(a).all()


def test_contact_speeds_and_resonance_depend_on_the_active_string():
    t0, k0 = impact("thumb", 55.0, 1.0)
    t1, k1 = impact("thumb", 110.0, 0.5)
    assert t0 == t1 and 1.0 < k1 / k0 < 1.2
    assert impact("thumb", 110.0, 1.0)[1] == 2.0 * k0
    early, hi = impact("pop", 110.0, 0.5)
    late, lo = impact("pop", 55.0, 1.0)
    assert early < late and hi == 2.0 * lo
    # Check the result at the audio output, including the actual time of the knock.
    for wire in (1, 4):
        p = dict(key=OPEN[wire - 1], string=wire, technique="thumb", rate=44100)
        hit = play(**p) - play(**p, clank=0.0)
        freq = 440.0 * 2 ** ((p["key"] - 69) / 12)
        lag, centre = impact("thumb", freq, 1.0)
        assert np.flatnonzero(hit)[0] / 44100.0 == pytest.approx(lag, rel=0.18)
        peak = np.argmax(abs(np.fft.rfft(hit[:900], 16384))) * 44100.0 / 16384
        assert peak == pytest.approx(centre, rel=0.13)


def test_selective_source_and_ir_roundtrip():
    for source in (BassGuitar(), FIXED, BassGuitar.roundwound()):
        assert "strike_model" not in source.to_spec()
    for source in (BassGuitar, BassGuitar.roundwound):
        with pytest.raises(ValueError, match="studio"):
            source(strike_model="travel")
    with pytest.raises(ValueError, match="strike_model"):
        BassGuitar.studio(strike_model="missing")
    np.testing.assert_array_equal(play(FIXED, technique="legacy"), play(technique="legacy"))
    line = cat(*(Note(37, 0.22, 0.71).param(string=3, technique=s) for s in STYLES))
    score = Song(Track("bass", TRAVEL)(line), sample_rate=16000, bpm=102).compile()
    restored = Score.from_json(score.to_json())
    np.testing.assert_array_equal(render_score(score).audio, render_score(restored).audio)


@pytest.fixture
def audit(monkeypatch):
    folder = Path(__file__).parents[1] / "tools"
    monkeypatch.syspath_prepend(str(folder))
    return runpy.run_path(str(folder / "bass_contact_audit.py"))


@pytest.mark.parametrize("base", [FIXED, TRAVEL])
def test_palm_response_only_affects_held_mutes(base):
    source = replace(base, palm_response=1.)
    assert "palm_response" not in base.to_spec()
    for mode in ("finger", "pick", "thumb", "pop"):
        np.testing.assert_array_equal(play(base, technique=mode), play(source, technique=mode))
    for fret in (0, 12):
        opts = dict(string=2, key=38+fret, time=1.2, rate=24000, technique="mute")
        x, y = play(base, **opts), play(source, **opts)
        assert x.shape == y.shape and np.isfinite(y).all()
        np.testing.assert_allclose(x[:2160], y[:2160], atol=1.e-10)
        assert (np.linalg.norm(y[18000:27000]) > np.linalg.norm(x[18000:27000])) == (fret == 0)
        opts["technique"] = "finger"
        np.testing.assert_array_equal(y, play(source, palm_mute=True, **opts))
    note = Note(48, .7).param(string=2, technique="mute")
    score = Song(Track("bass", source)(note), sample_rate=16000, bpm=90).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


def test_palm_response_rejects_bad_values_and_non_studio_voices():
    for value in (True, np.nan, -1., 1.1):
        with pytest.raises(ValueError, match="palm_response"):
            replace(TRAVEL, palm_response=value)
    for make in (BassGuitar, BassGuitar.articulated, BassGuitar.roundwound):
        with pytest.raises(ValueError, match="studio"):
            make(palm_response=.5)


def test_onset_check_keeps_original_and_requires_a_sustained_attack(audit):
    before = audit["before_attack"]
    x = np.full(60000, 0.01)
    assert not before(x, 4400)
    x[4400:4500] = 0.8
    assert not before(x, 4400)
    x[4400:] = 0.8
    assert not before(x, 441)
    assert before(x, 4400)


@pytest.mark.parametrize("shift", [-1, 0, 1])
def test_pitch_diagnostic_requires_repeated_low_harmonics(audit, shift):
    estimate = audit["pitch_evidence"]
    t = np.arange(44100) / 44100
    expected = 196.0 * 2.0 ** (shift / 12.0)
    phase = 2 * np.pi * expected * t
    tone = np.sin(phase) + 1.2 * np.sin(2 * phase)
    evidence = estimate(tone, 55)
    assert evidence["frames"] == 5 and evidence["semitones"] == shift
    assert evidence["estimate_hz"] == pytest.approx(expected, abs=0.3)
    for unsupported in (np.sin(3 * phase), tone[:5500], np.zeros_like(t)):
        assert estimate(unsupported, 55)["semitones"] is None


def test_audit_has_no_recording_reuse_and_does_not_replace_primary_results(tmp_path, audit):
    wave = play(key=33, rate=44100, technique="finger", time=1.6, seed=4433, string=3)
    for fx in TRAVEL.inserts():
        wave = fx.process(wave[None], RenderContext(44100, 60))[0]
    wave /= np.max(abs(wave))
    wave = np.r_[np.zeros(4410), wave]
    wave[200:400] = 0.17
    p = tmp_path / "bass.wav"
    wavfile.write(p, 44100, (32767 * wave).astype("int16"))
    case = dict(
        pitch=33,
        fret=0,
        mode="finger",
        string=3,
        bass=1,
        path=str(p),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    )
    check = audit["audit"]
    with pytest.raises(ValueError, match="duplicate"):
        check([case] * 2)
    with pytest.raises(ValueError, match="reused"):
        check([case], dict(styles=list(STYLES), sources=[case["sha256"]]))
    data = check([case])
    json.dumps(data, allow_nan=False)
    assert data["original"]["all"]["n"] == 1 and data["checked"]["all"]["n"] == 1
    assert data["notes"][0]["corrected_start"] > data["notes"][0]["start"]
    assert data["checked"]["all"]["mean"]["travel"]["attack"] < data["original"]["all"]["mean"]["travel"]["attack"]
