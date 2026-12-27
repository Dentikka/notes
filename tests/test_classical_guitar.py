from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from notes import ClassicalGuitar, ClassicalPair, Note, NylonGuitar, Score, Song, Track, place, strum
from notes.engine import RenderContext, Voice, build_effect, build_instrument, render_score
from notes.engine.coil import OPEN
from notes.engine.mixer import _render_voices
from notes.engine.nylon import modal_response
from notes.export.midi import write_midi


def wave(source, key=57, *, rate=24000, dur=0.5, vel=0.6, seed=12, **params):
    v = Voice(440.0 * np.exp2((key - 69) / 12.0), key, dur, vel, params)
    return source.voice_with_lead(v, RenderContext(rate, 88.0), np.random.default_rng(seed))


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
def test_dynamic_range(rate):
    g = ClassicalGuitar()
    for j, key in enumerate(OPEN, 1):
        for fret in (0, 19):
            lead, y = wave(g, key + fret, string=j, rate=rate, dur=0.073)
            assert len(y) == round(0.073 * rate) + round(0.095 * rate)
            assert len(lead) <= round(g.lead_time() * rate) and abs(lead[-1]) < 1e-10
            assert np.isfinite(y).all() and abs(y).max() > 0.0001 and abs(y[-1]) < 1.0e-5
            assert y[0] == 0.0
        assert not wave(g, key, rate=rate, vel=0.0)[1].any()
        assert not wave(g, key, rate=rate, dur=0.0)[1].any()


def test_explicit_technique_overrides_and_seed_isolation():
    g = ClassicalGuitar()
    lead, y = wave(g, string=4)
    p, z = wave(g, string=4, technique="pick")
    assert not np.array_equal(y, z)
    np.testing.assert_array_equal(wave(replace(g, technique="pick"), string=4)[1], z)
    np.testing.assert_array_equal(wave(replace(g, pick_lead=0.035), string=4)[1], y)
    np.testing.assert_array_equal(wave(g, dur=0.9, string=4)[0], lead)
    np.testing.assert_array_equal(wave(g, dur=0.9, string=4, technique="pick")[0], p)
    assert wave(g, pick_lead=0.0)[0] is None
    assert wave(g, contact=0.0)[0] is None
    assert wave(g, legato=True)[0] is None
    assert not np.array_equal(y, wave(g, string=3)[1])
    assert not np.array_equal(y, wave(g, string=4, seed=14)[1])
    assert not np.array_equal(y, wave(g, string=4, pick_position=0.09)[1])
    assert not np.array_equal(y, wave(g, string=4, bend=1.0, bend_time=0.15)[1])


def test_mode_floor_and_damping_at_high_frets():
    for j, root in enumerate(OPEN):
        for finger in (False, True):
            for fret in range(20):
                f = 440 * 2 ** ((root + fret - 69) / 12)
                h, freq, db, rate, front, trim = modal_response(j, fret, f, 0.64, finger, 44100)
                assert freq[0] == pytest.approx(f) and np.all(np.diff(freq) > 0)
                assert np.all(rate > 0) and np.isfinite(db).all()
                assert np.min(front) >= -2.5 and np.max(front) <= 35.0
                assert np.min(h) == 1 and freq.max() < 14000 and -6 <= trim <= 14


def test_soft_pick_preset_and_overrides():
    v = ClassicalGuitar.soft_pick()
    assert v == ClassicalGuitar(technique="pick", pick_hardness=0.12, register_balance=1.0, contact=0.25)
    assert v == build_instrument(v.to_spec())
    assert replace(v, width=0.3) == ClassicalGuitar.soft_pick(width=0.3)
    assert not np.array_equal(wave(v)[1], wave(ClassicalGuitar(technique="pick"))[1])


def test_dynamic_anchors_and_colour_on_held_notes():
    g = ClassicalGuitar()
    delta = []
    for j, key in enumerate(OPEN, 1):
        for fret in (0, 5, 12, 17):
            contrast = []
            for technique in ("finger", "pick"):
                samples = [
                    wave(g, key + fret, string=j, dur=0.115, technique=technique, vel=v)[1][:2400]
                    for v in (0.25, 0.4, 0.6, 0.75, 0.9, 1.0)
                ]
                assert np.all(np.diff([np.linalg.norm(q) for q in samples]) > 0)
                p = abs(np.fft.rfft(samples[2] * np.hanning(2400))) ** 2
                contrast.append(10 * np.log10(p[250:].sum() / p.sum()))
            delta.append(contrast[1] - contrast[0])
    assert np.median(delta) > 5.0 and np.sum(np.array(delta) > 0) >= 21


@pytest.mark.parametrize(
    "kw",
    [
        dict(technique="bad"),
        dict(technique=1),
        dict(contact=None),
        dict(contact=-1.0),
        dict(pick_hardness=np.nan),
        dict(pick_lead=-1.0),
        dict(pick_lead=0.1),
        dict(pick_position=True),
    ],
)
def test_bad_keys(kw):
    with pytest.raises(ValueError):
        ClassicalGuitar(**kw)
    with pytest.raises(ValueError):
        wave(ClassicalGuitar(), **kw)


def test_same_string_override_and_explicit_hand_stops():
    rate = 24000
    model = ClassicalGuitar(pick_lead=0.0)

    def dry(events, m=model):
        score = Song(Track("source", m)(place(events)), bpm=60, seed=8, sample_rate=rate).compile()
        return _render_voices(m, score.events, score.tempo_map(), RenderContext(rate, 60.0), rate, "source")

    a = Note(52, 0.95).param(string=5)
    b = Note(54, 0.37).param(string=5)
    c = Note(55, 0.37).param(string=3, damp_strings=(5,))
    for note in (b, c):
        np.testing.assert_array_equal(dry([(0, a), (0.3, note)])[7200:], dry([(0.3, note)])[7200:])
    wet = dry([(0, a), (0.3, b)], replace(model, damp_replucks=False))
    assert not np.array_equal(wet[7200:], dry([(0.3, b)])[7200:])
    assert not np.array_equal(dry([(0, a)]), dry([(0, a)], replace(model, sympathetic=1.0)))


def test_roundtrip_and_same_midi(tmp_path):
    part = strum((None, 0, 2, 2, 1, 0), dur=1.0, spread=Fraction(1, 12)).param(technique="pick")

    def score(v):
        return Song(Track("guitar", v)(part), seed=23, sample_rate=24000).compile()

    g = ClassicalGuitar(width=0.89, register_balance=0.78, sympathetic=0.73)
    assert g == build_instrument(g.to_spec())
    s = score(g)
    assert (
        write_midi(s, tmp_path / "s.mid").read_bytes()
        == write_midi(score(NylonGuitar()), tmp_path / "old.mid").read_bytes()
    )
    out = render_score(s).audio
    assert out.ndim == 2 and not np.array_equal(out[0], out[1])
    np.testing.assert_array_equal(out, render_score(Score.from_json(s.to_json())).audio)


@pytest.mark.parametrize("rate", [8000, 22050, 44100, 48000, 96000])
def test_pair_preserves_mono(rate):
    x = np.random.default_rng(42).normal(size=(1, rate // 10))
    ctx = RenderContext(rate, 90.0)
    p = ClassicalPair(width=0.9)
    assert p == build_effect(p.to_spec())
    y = p.process(x, ctx)
    assert y.shape == (2, x.shape[1]) and not np.array_equal(y[0], y[1])
    np.testing.assert_allclose(y.sum(0) / np.sqrt(2.0), x[0], atol=2.0e-15)
    np.testing.assert_allclose(p.process(y, ctx).sum(0), y.sum(0), atol=2.0e-15)
    assert p.process(np.empty((1, 0)), ctx).shape == (2, 0)
    assert not p.process(np.zeros_like(x), ctx).any()
    for value in (1.51, -1.0, np.inf, True):
        with pytest.raises(ValueError):
            ClassicalPair(width=value)
        with pytest.raises(ValueError):
            ClassicalGuitar(width=value)
