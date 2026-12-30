import importlib
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from notes import RockKit, Score, Song, Track, hit, place, snare_buzz, snare_flam, snare_roll
from notes.engine import RenderContext, Voice, render_score
from notes.engine.mixer import _render_track
from notes.engine.snare_contact import contact_times, damp_earlier
from notes.engine.snare_profiles import CENTRES, CLUB, LEVELS, NOISE_TIMES, STUDIO


def play(kit, rate=22050, vel=0.71, key=38, seed=59, **params):
    v = Voice(0.0, key, 0.125, vel, params)
    return kit.voice(v, RenderContext(rate, 100.0), np.random.default_rng(seed))


def test_studio_wire_bloom_only_changes_engaged_snare():
    base = RockKit.acoustic(stick_pulse=1., snare_settle=1., snare_low_mode=1.)
    kit = replace(base, wire_bloom=1.)
    assert "wire_bloom" not in base.to_spec()
    for bad in (True, np.nan, -.1, 1.1):
        with pytest.raises(ValueError, match="wire_bloom"):
            replace(base, wire_bloom=bad)
    with pytest.raises(ValueError, match="wire_bloom"):
        RockKit.acoustic(snare_model="club", wire_bloom=1.)
    for opts in (dict(key=36), dict(rimshot=1.), dict(snare_mute=1.), dict(snare_model="club"), dict(wires=0.)):
        np.testing.assert_array_equal(play(base, **opts), play(kit, **opts))
    for rate in (16000, 44100, 96000):
        a, b = [play(model, rate) for model in (base, kit)]
        assert np.isfinite(b).all() and not np.array_equal(a, b)
        np.testing.assert_array_equal(play(base, rate, wire_bloom=1.), b)
        np.testing.assert_array_equal(play(kit, rate, wire_bloom=0.), a)


def test_studio_low_mode_changes_energy_distribution_only():
    base = RockKit.acoustic(stick_pulse=1., snare_settle=1.)
    kit = replace(base, snare_low_mode=1.)
    assert "snare_low_mode" not in base.to_spec()
    for bad in (True, np.nan, -.1, 1.1):
        with pytest.raises(ValueError, match="snare_low_mode"):
            replace(base, snare_low_mode=bad)
    with pytest.raises(ValueError, match="snare_low_mode"):
        RockKit.acoustic(snare_model="club", snare_low_mode=.5)
    for opts in (dict(key=36), dict(rimshot=1.), dict(snare_mute=1.), dict(snare_model="club")):
        np.testing.assert_array_equal(play(base, **opts), play(kit, **opts))
    for rate in (8000, 24000, 44100, 96000):
        a, b = [play(model, rate) for model in (base, kit)]
        np.testing.assert_array_equal(play(base, rate, snare_low_mode=1.), b)
        n = round(.025*rate)
        assert np.linalg.norm(a[:n]) == pytest.approx(np.linalg.norm(b[:n]))
        window = np.hanning(round(.08*rate))
        p, q = [abs(np.fft.rfft(x[:len(window)]*window, rate)) for x in (a, b)]
        assert np.linalg.norm(q[95:135]) > np.linalg.norm(p[95:135])


def test_rim_response_tracks_velocity_without_altering_other_strokes():
    base = RockKit.acoustic(snare_model="club")
    kit = replace(base, rim_response=1.)
    assert "rim_response" not in base.to_spec()
    for bad in (-1., True, np.nan, 1.01):
        with pytest.raises(ValueError, match="rim_response"):
            replace(base, rim_response=bad)
    with pytest.raises(ValueError, match="rim_response"):
        RockKit.acoustic(rim_response=1.)
    for opts in ({}, dict(rimshot=1., wires=0.), dict(snare_mute=.5, rimshot=1.),
                 dict(key=36), dict(snare_model="studio"), dict(snare_model="legacy")):
        np.testing.assert_array_equal(play(base, **opts), play(kit, **opts))
    for sr in (8000, 44100, 96000):
        def strike(v, sr=sr):
            return play(kit, sr, vel=v, rimshot=1.)
        strong = strike(.9)
        old = play(base, sr, vel=.9, rimshot=1.)
        np.testing.assert_array_equal(strong, play(base, sr, vel=.9, rimshot=1., rim_response=1.))
        n = round(.025*sr)
        assert np.linalg.norm(strong[:n]) == pytest.approx(np.linalg.norm(old[:n]))
        def tail_ratio(x, sr=sr):
            return np.linalg.norm(x[sr//6:])/np.linalg.norm(x)
        assert tail_ratio(strong) < .6*tail_ratio(strike(.3))


@pytest.mark.parametrize("model", ["studio", "club"])
def test_stick_pulse_preserves_strike_energy_and_tail(model):
    base = RockKit.acoustic(snare_model=model, snare_settle=1.)
    kit = replace(base, stick_pulse=1.)
    assert "stick_pulse" not in base.to_spec()
    for bad in (-1., True, np.nan, 1.01):
        with pytest.raises(ValueError, match="stick_pulse"):
            replace(base, stick_pulse=bad)
    with pytest.raises(ValueError, match="stick_pulse"):
        RockKit(stick_pulse=.5)
    np.testing.assert_array_equal(play(base, key=36), play(kit, key=36))
    for rate in (8000, 44100, 96000):
        for params in (dict(hit_position=.9), dict(rimshot=1.), dict(snare_mute=.5), dict(wires=0.)):
            a, b = [play(x, rate, **params) for x in (base, kit)]
            n = int(np.ceil(.009*rate))
            assert not np.array_equal(a[:n], b[:n])
            np.testing.assert_allclose(a[n:], b[n:], atol=1.e-13, rtol=0.)
            assert np.linalg.norm(a[:n]) == pytest.approx(np.linalg.norm(b[:n]), rel=1.e-12)
            np.testing.assert_array_equal(play(base, rate, stick_pulse=1., **params), b)


@pytest.mark.parametrize("model", ["studio", "club"])
def test_wire_rebound_is_optional_and_respects_bare_heads(model):
    base = RockKit.acoustic(snare_model=model)
    kit = replace(base, snare_settle=1.)
    assert "snare_settle" not in base.to_spec()
    for bad in (-1., True, np.nan, 1.01):
        with pytest.raises(ValueError, match="snare_settle"):
            replace(base, snare_settle=bad)
    with pytest.raises(ValueError, match="snare_settle"):
        RockKit(snare_settle=.5)
    for params in (dict(wires=0.), dict(rimshot=1.), dict(key=36)):
        np.testing.assert_array_equal(play(base, **params), play(kit, **params))
    for rate in (8000, 22050, 44100, 96000):
        a = play(base, rate)
        b = play(kit, rate)
        assert np.isfinite(b).all()
        np.testing.assert_array_equal(play(kit, rate, snare_settle=0.), a)
        np.testing.assert_array_equal(play(base, rate, snare_settle=1.), b)
        if rate >= 22050:
            assert not np.array_equal(a, b)
            n = round(.025*rate)
            assert np.linalg.norm(b[:n]) == pytest.approx(np.linalg.norm(a[:n]))
    if model == "club":
        before, after = [play(g, snare_mute=1.) for g in (base, kit)]
        assert np.linalg.norm(after[800:]) < np.linalg.norm(before[800:])
    score = Song(Track("kit", kit)(hit("snare", .1, .6)), sample_rate=22050).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize("model", ["studio", "club"])
def test_finite_repeatable_continuous_strikes(rate, model):
    kit = RockKit.acoustic(snare_model=model)
    x = play(kit, rate)
    assert np.isfinite(x).all() and np.max(abs(x)) > 0.02 and x[-1] == 0.0
    np.testing.assert_array_equal(x, play(kit, rate))
    assert not np.array_equal(x, play(kit, rate, seed=60))
    assert not np.array_equal(x, play(kit, rate, wires=0.0))
    assert not np.any(play(kit, rate, vel=0.0))
    assert np.linalg.norm(play(kit, rate, vel=0.25)) < np.linalg.norm(x)


def test_modes_and_controls_are_checked_and_do_not_mutate_profiles():
    snapshots = {k: v.copy() for k, v in LEVELS.items()}
    for key, v in LEVELS.items():
        modes = STUDIO if key.startswith("studio") else CLUB
        assert len(v) == sum(len(t) for f, t in modes) + len(NOISE_TIMES) * len(CENTRES)
    for model in ("studio", "club"):
        kit = RockKit.acoustic(snare_model=model)
        x = play(kit)
        for setting in (
            dict(tune=2.0),
            dict(hit_position=0.87),
            dict(snare_mute=0.9),
            dict(rimshot=0.95),
            dict(wire_brightness=0.75),
        ):
            y = play(kit, **setting)
            assert np.isfinite(y).all() and not np.array_equal(y, x)
        np.testing.assert_array_equal(play(kit, wires=0.0), play(replace(kit, wires=0.0)))
        assert len(play(kit, decay=0.5)) == round(len(x) * 0.5)
        for key in ("snare_mute", "hit_position", "wires", "rimshot"):
            for bad in (-1.0, 1.05, True, np.nan, "high"):
                with pytest.raises(ValueError):
                    play(kit, **{key: bad})
        for key in ("snare_mute", "wires", "rimshot"):
            with pytest.raises(ValueError):
                play(kit, key=36, **{key: 0.4})
    for key, v in LEVELS.items():
        np.testing.assert_array_equal(snapshots[key], v)


def test_partial_palm_contact_preserves_more_ring_than_full_contact():
    kit = RockKit.acoustic(snare_model="club", wires=0.0)

    def hit_at(p):
        return play(kit, rate=44100, snare_mute=p)

    def sustain(x):
        return np.linalg.norm(x[1300:4500]) / np.linalg.norm(x[:1100])

    half = hit_at(0.5)
    assert sustain(half) > 1.8 * sustain(hit_at(1.0))
    for delta in (-0.00001, 0.00001):
        assert np.linalg.norm(hit_at(0.5 + delta) - half) < 0.001 * np.linalg.norm(half)


def test_fully_covered_head_does_not_recover_open_rim_energy():
    kit = RockKit.acoustic(snare_model="club")
    free = play(kit, rimshot=1.0)
    covered = play(kit, snare_mute=1.0, rimshot=1.0)
    np.testing.assert_allclose(covered, play(kit, snare_mute=1.0), atol=1e-12)
    assert np.linalg.norm(covered) < np.linalg.norm(free)


def test_legacy_and_unrelated_voices():
    original = RockKit()
    assert "snare_model" not in original.to_spec()
    changed = replace(original, snare_model="club")
    for key in (36, 42, 45, 49):
        np.testing.assert_array_equal(play(original, key=key), play(changed, key=key))
    np.testing.assert_array_equal(play(original), play(changed, snare_model="legacy"))
    with pytest.raises(ValueError):
        play(original, snare_mute=0.9)
    with pytest.raises(ValueError):
        RockKit(snare_model="invalid")
    with pytest.raises(ValueError):
        RockKit.acoustic(resonant_snare=True)


def test_contact_suppresses_only_earlier_snare_motion():
    events = Song(
        Track("kit", RockKit.acoustic())(
            place([(0, hit("snare")), (0, hit("kick")), (0.1, hit("snare").param(snare_mute=1.0))])
        ),
        bpm=60,
        sample_rate=16000,
    ).compile()
    ctx = RenderContext(16000, 60)
    seq = events.events_of("kit")
    marks = contact_times(seq, events.tempo_map(), ctx)
    assert marks == [(1600, 1.0)]
    for event in seq:
        at = round(16000 * float(event.time))
        u = damp_earlier(np.ones(4000), event, at, marks, 16000)
        if at or event.pitch == 36:
            assert (u == 1.0).all()
        else:
            assert (u[:1601] == 1.0).all()
            assert u[3200] < 0.001


def test_overheads_and_short_roll_roundtrip():
    music = snare_roll(0.45, hits=6, vel=0.52, end_vel=0.78, seed=17).param(hit_position=0.49)
    kit = RockKit.acoustic(snare_model="club")

    def score(obj):
        return Song(Track("kit", obj)(music), seed=11, bpm=91, sample_rate=16000, loudness=None).compile()

    s = score(replace(kit, shell_overheads=0.45, shell_ambience=0.25))
    _, direct, _ = _render_track(score(kit), "kit")
    _, wet, _ = _render_track(s, "kit")
    assert np.linalg.norm((direct - wet)[:, :32]) == 0.0
    assert not np.array_equal(direct, wet)
    np.testing.assert_array_equal(render_score(Score.from_json(s.to_json())).audio, render_score(s).audio)


def test_gesture_clock_is_exact_and_preserves_every_hit():
    def events(m):
        return Song(Track("kit", RockKit())(m), bpm=99).compile().events_of("kit")

    f = snare_flam(1, gap=Fraction(1, 17), vel=0.84)
    notes = events(f)
    assert f.dur == 1 and len(notes) == 2 and notes[1].time == Fraction(1, 17) and notes[0].vel < notes[1].vel
    b = snare_buzz(hits=7)
    taps = events(b)
    assert b.dur == Fraction(1, 2) and len(taps) == 7 and np.all(np.diff([t.vel for t in taps]) < 0)
    assert np.all(np.diff(np.diff([float(t.time) for t in taps])) < 0)
    r = snare_roll(3, hits=45, seed=43, vel=0.31, end_vel=0.8)
    q = events(r)
    assert r.dur == 3 and len(q) == 45 and q[0].time == 0
    assert (q[0].vel, q[-1].vel) == pytest.approx((0.31, 0.8))
    assert q == events(snare_roll(3, hits=45, seed=43, vel=0.31, end_vel=0.8))
    assert q != events(snare_roll(3, hits=45, seed=45, vel=0.31, end_vel=0.8))
    assert all(t.time == Fraction(i, 15) for i, t in enumerate(events(snare_roll(3, hits=45, feel=0.0))))
    for bad in (
        lambda: snare_roll(hits=1),
        lambda: snare_roll(feel=-0.2),
        lambda: snare_buzz(hits=False),
        lambda: snare_flam(gap=0.25),
        lambda: snare_flam(vel=np.nan),
    ):
        with pytest.raises(ValueError):
            bad()


def test_measurement_distinguishes_gain_from_timbre(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    audit = importlib.import_module("snare_contact_audit")
    x = play(RockKit.acoustic(), 44100)
    err = audit.errors(audit.features(x), audit.features(x * 0.5))
    assert err["sc"] == 0 and err["level_bias"] == pytest.approx(-6.0206, abs=0.0001)
    assert err["spectrum_db"] < 1.0e-6
    with pytest.raises(ValueError):
        audit.features(np.zeros(44100))


def test_roll_control_changes_only_late_audio(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    audit = importlib.import_module("snare_roll_audit")
    seq = audit.sequence("roll", 0.76, 71, 1.0)
    assert len(seq) == 45 and np.all(np.diff([t for t, v in seq]) > 0)
    hits = [(0, np.ones(4096)), (2400, np.ones(4096))]
    a, b = [audit.combine(hits, gate) for gate in (False, True)]
    np.testing.assert_array_equal(a[:2000], b[:2000])
    assert a[2400] == 2 and b[2400] == 1
    assert (hits[0][1] == 1.0).all()
    x = np.random.default_rng(1089).normal(size=audit.WIDTH)
    for k, v in audit.texture(x).items():
        np.testing.assert_allclose(v, audit.texture(0.5 * x)[k], atol=1.0e-8)
    with pytest.raises(ValueError):
        audit.texture(np.zeros(audit.WIDTH))
