"""Cross-string motion must obey the actual fingering, dynamics and tempo."""

from dataclasses import replace

import numpy as np
import pytest
from notes import BassGuitar, Note, Score, SingleCoilGuitar, Song, SteelGuitar, Track, place
from notes.engine import RenderContext, build_instrument, render_score
from notes.engine.mixer import _render_voices
from notes.engine.open_strings import _free, _ring, extra_tail

MODELS = [BassGuitar.articulated(), SingleCoilGuitar.nickel_neck(amplified=False), SteelGuitar(attack="prepared")]


def score(model, notes, sr=24000, a4=440.0):
    return Song(Track("part", model)(place(notes)), bpm=60, seed=84, sample_rate=sr, a4=a4, loudness=None).compile()


def mono(model, notes, sr=24000, a4=440.0):
    s = score(model, notes, sr, a4)
    ctx = RenderContext(sr, 60.0, a4=a4, seed=84)
    return _render_voices(model, s.events_of("part"), s.tempo_map(), ctx, sr * 2, "part")


def note(model, gate=0.14, vel=0.7, **kw):
    return Note(51 if isinstance(model, BassGuitar) else 72, gate, vel).param(string=1, **kw)


@pytest.mark.parametrize("model", MODELS)
def test_independent_free_strings(model):
    wet = replace(model, sympathetic=1.0)
    count = 4 if isinstance(model, BassGuitar) else 6
    notes = [(0, note(model))]
    dry = mono(model, notes)
    ringing = mono(wet, notes)
    assert np.linalg.norm(ringing[7000:12000]) > 1.0e-6
    assert not dry[7000:].any()
    # Touching all the other strings suppresses every resonance.
    damped = mono(wet, [(0, note(model, damp_strings=list(range(2, count + 1))))])
    np.testing.assert_array_equal(dry, damped)
    # The low string can outlive the stroke, even after the primary release.
    lone = [(0, note(model, damp_strings=tuple(range(2, count))))]
    wave = mono(wet, lone) - dry
    peak = abs(np.fft.rfft(wave[8000:28000] * np.hanning(20000), 240000)).argmax() / 10
    expected = 440 * 2 ** (((28 if count == 4 else 40) - 69) / 12)
    assert abs(peak - expected) < 0.3
    assert np.std(wave[6000:13000]) > np.std(wave[19000:26000])
    assert np.max(abs(mono(wet, [(0, note(model, vel=0.0))]))) < 1.0e-12
    assert "sympathetic" not in model.to_spec()
    assert extra_tail(model) == 0.0 and extra_tail(wet) > 1.0
    assert build_instrument(wet.to_spec()) == wet


@pytest.mark.parametrize("model", MODELS)
def test_hand_stop_mutes_direct_and_reset_is_exact(model):
    count = 4 if isinstance(model, BassGuitar) else 6
    # Hold a single wire. A silent gesture on another wire at .5 s
    # stops the old note but does not insert a new tone.
    a = note(model, gate=1.6)
    b = Note(40 if count == 4 else 52, 0.15, 0.0).param(string=count, damp_strings=(1,))
    straight = mono(model, [(0, a)])
    stopped = mono(model, [(0, a), (0.5, b)])
    np.testing.assert_array_equal(straight[:11880], stopped[:11880])
    assert not stopped[12000:].any()
    assert np.linalg.norm(straight[12000:18000]) > 0.001
    # Stop an idle low E. Its stored vibration may not return after release.
    a = note(model, damp_strings=tuple(range(2, count)))
    wet = replace(model, sympathetic=1.0)
    y = mono(wet, [(0, a), (0.5, b)])
    assert np.linalg.norm(y[7200:10000]) > 1.0e-7
    assert not y[12000:].any()


@pytest.mark.parametrize("rate", [8000, 22050, 44100, 48000, 96000])
def test_open_tuning_follows_a4(rate):
    g = SingleCoilGuitar(sympathetic=1.0, amplified=False)
    y = mono(g, [(0, note(g, damp_strings=(2, 3, 4, 5)))], rate, 432.0)
    frame = y[rate // 2 : rate + rate // 2]
    peak = abs(np.fft.rfft(frame * np.hanning(len(frame)), rate * 4)).argmax() / 4
    assert abs(peak - 432 * 2 ** ((40 - 69) / 12)) < 0.2


def test_blocked_spans_are_unioned():
    assert list(_free([(3, 7), (4, 9), (13, 15), (9, 10), (0, 1)], 19)) == [(1, 3), (10, 13), (15, 19)]


def test_resonant_feed_selects_frequency_and_stays_bounded():
    sr = 24000
    t = np.arange(sr * 4) / sr

    def level(hz):
        x = np.sin(2 * np.pi * hz * t)
        out = _ring(x, np.zeros_like(x), 110.0, sr, 1.8, 0.01)
        return abs(out[-sr:]).max()

    assert 0.04 < level(110.0) < 0.045
    # Check the measured decay bandwidth against the two-pole transfer.
    pole = np.exp((-np.log(1000.) / 1.8 + 2j*np.pi*110.)/sr)
    for hz in (105.,110.,115.,130.):
        z = np.exp(-2j*np.pi*hz/sr)
        expected = .088*(1.-abs(pole))*pole.imag / abs((1.-z*pole)*(1.-z*pole.conjugate()))
        assert level(hz) == pytest.approx(expected,rel=1.e-4)


def test_return_is_before_amp_and_after_source_gain():
    g = SingleCoilGuitar.nickel_neck(sympathetic=1.25, amplified=False)
    y = mono(g, [(0, note(g))])
    atten = mono(g, [(0, note(g, source_gain_db=-6.0))])
    np.testing.assert_allclose(atten, y * 10 ** (-6.0 / 20.0), atol=1.0e-11, rtol=0.0)
    assert np.std(y[8000:12000]) > 1.0e-8
    for model in MODELS:
        voice = replace(model, sympathetic=0.8)
        first = note(voice, damp_strings=(3,))
        s = score(voice, [(0.17, first), (0.54, first)])
        other = Score.from_json(s.to_json())
        assert s == other
        np.testing.assert_array_equal(render_score(s).audio, render_score(other).audio)


@pytest.mark.parametrize("invalid", [True, -0.01, 3.01, np.inf, np.nan, None, "1"])
def test_bad_gain(invalid):
    for model in MODELS:
        with pytest.raises(ValueError, match="sympathetic"):
            replace(model, sympathetic=invalid)


@pytest.mark.parametrize("invalid", [True, (True,), (-1,), (0,), (5,), ("1",), (0.3,)])
def test_bad_damping(invalid):
    model = MODELS[0]
    with pytest.raises(ValueError, match="damp_strings"):
        mono(model, [(0, note(model, damp_strings=invalid))])
