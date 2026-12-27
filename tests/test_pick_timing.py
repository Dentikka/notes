import numpy as np
import pytest

from notes import Note, Score, SingleCoilGuitar, Song, Track
from notes.ears import palm_stop, pick_onsets
from notes.engine import RenderContext, Voice, render_score
from notes.engine.mixer import _render_voices
from notes.export.midi import write_midi


def render(p, span=None, duration=0.06, **kw):
    hz = 440 * np.exp2((p - 69) / 12)
    model = SingleCoilGuitar.nickel_neck(amplified=False, palm_timing="gate")
    params = dict(string=6, palm_mute=True)
    if span is not None:
        params["palm_span"] = span
    params.update(kw)
    return model.voice(Voice(hz, p, duration, 0.75, params), RenderContext(24000, 60.0), np.random.default_rng(26))


def test_independent_gate_is_a_real_physical_duration():
    short = render(40)
    long = render(40, 0.39)
    assert len(long) == round(0.45 * 24000) and len(short) == round(0.12 * 24000)
    assert np.linalg.norm(long[4000:5500]) > 0.01
    np.testing.assert_array_equal(long, render(40, None, 0.39))
    np.testing.assert_array_equal(short, render(40, 0.06, 0.39))


@pytest.mark.parametrize(
    "bad",
    [
        dict(span=0),
        dict(span=np.nan),
        dict(span=True),
        dict(span=3.01),
        dict(palm_close=0.01),
        dict(mute_decay=0.04),
        dict(palm_timing="fret"),
        dict(string=None),
        dict(palm_mute=False),
    ],
)
def test_wrong_controls(bad):
    with pytest.raises(ValueError):
        render(40, **{"span": 0.36, **bad})
    with pytest.raises(ValueError):
        SingleCoilGuitar().release_time_for(dict(palm_span=0.36, string=5, palm_mute=True))


def test_repluck_and_hand_stop_override_span(tmp_path):
    model = SingleCoilGuitar.nickel_neck(amplified=False)
    first = Note(40, 0.052, 0.75).param(string=6, palm_mute=True)

    def score(line):
        return Song(Track("source", model)(line), bpm=60, seed=30, sample_rate=24000, loudness=None).compile()

    line = first.param(palm_span=0.63)
    s = score(line)
    assert write_midi(s, tmp_path / "a.mid").read_bytes() == write_midi(score(first), tmp_path / "b.mid").read_bytes()
    y = render_score(s).audio
    assert y.shape[1] > 0.39 * 24000
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)

    def synth(phrase):
        q = score(phrase)
        return _render_voices(model, q.events, q.tempo_map(), RenderContext(24000, 60), 24000, "source")

    for string in (6, 5):
        later = Note(45, 0.11, 0.73).shift(0.155).param(string=string, damp_strings=(6,))
        if string == 6:
            later = Note(45, 0.11, 0.73).shift(0.155).param(string=6)
        np.testing.assert_array_equal(synth(line | later)[3720:], synth(later)[3720:])
    other = Note(45, 0.11, 0.73).shift(0.155).param(string=5)
    assert np.linalg.norm(synth(line | other)[8400:9400]) > 0.0


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000, 96000])
def test_estimated_stop_and_onset(sr):
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * 110 * t) * 10 ** (-4 * t)
    info = palm_stop(x, sr, pitch=45, string=5)
    assert info.decay_time == pytest.approx(0.216, abs=0.015)
    assert 0.21 < info.span < 0.28 and info.tonal_fraction > 0.97
    assert palm_stop(x[: sr // 6], sr, pitch=45, string=5).censored
    samples = np.zeros((2, 2 * sr))
    samples[1, sr:] = x
    hit = pick_onsets(samples, sr, [0.35, 1.027])
    assert hit[0].onset is None and hit[1].onset == pytest.approx(1.0, abs=0.005)
    assert pick_onsets(samples, sr, []) == ()


def test_no_false_completion_from_wrong_pitch_or_cut():
    t = np.arange(44100) / 44100
    for x in (np.zeros(len(t)), np.cos(2 * np.pi * 311 * t)):
        a = palm_stop(x, 44100, pitch=40, string=6)
        assert a.span is None and not a.censored
    a = palm_stop(np.sin(2 * np.pi * 82.41 * t), 44100, pitch=40, string=6)
    assert a.span is None and a.censored
    for params in [dict(pitch=38, string=6), dict(pitch=70, string=6), dict(pitch=40, string=False)]:
        with pytest.raises(ValueError):
            palm_stop(t, 44100, **params)
    for stamp in [-1, 1.1, np.nan, True]:
        with pytest.raises(ValueError):
            pick_onsets(t, 44100, [stamp])
    for y in [t[:10], np.full_like(t, np.nan), np.zeros((16, len(t)))]:
        with pytest.raises(ValueError):
            pick_onsets(y, 44100, [0.02])
