from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Rest, Score, Song, Track, Violin, cat
from notes.engine import build_instrument, render_score
from notes.engine.base import RenderContext, Voice
from notes.engine.bow_phrase import bow_phrases
from notes.engine.violin_bridge import _weights, envelope
from notes.export.midi import write_midi


def wave(source, pitch=69.0, *, sr=16000, length=0.48, vel=0.65, seed=82, **params):
    v = Voice(440 * 2 ** ((pitch - 69) / 12), pitch, length, vel, params)
    return source.voice(v, RenderContext(sr, 60.0), np.random.default_rng(seed))


def test_disabled_and_spec():
    v = Violin()
    spec = v.to_spec()
    for name in ("violin_model", "violin_string", "bow_grain"):
        spec.pop(name)
    np.testing.assert_array_equal(wave(v), wave(build_instrument(spec)))
    solo = Violin.concert(violin_string="D", bow_grain=0.6)
    assert solo == build_instrument(solo.to_spec())
    assert not np.array_equal(wave(v), wave(solo))


@pytest.mark.parametrize(
    "bad",
    [
        dict(violin_string="B"),
        dict(violin_string=0),
        dict(bow_grain=-0.1),
        dict(bow_grain=np.nan),
        dict(bow_grain=True),
        dict(bow_grain=2.0),
    ],
)
def test_bad_fingering_and_texture(bad):
    with pytest.raises(ValueError):
        Violin.concert(**bad)
    with pytest.raises(ValueError):
        wave(Violin.concert(), **bad)


def test_wrong_model_or_unplayable_stop():
    with pytest.raises(ValueError):
        Violin(violin_model="missing")
    with pytest.raises(ValueError):
        Violin(violin_string="D")
    for key, wire in ((75, "E"), (73, "G"), (87, "A"), (54, "G"), (106, "E")):
        with pytest.raises(ValueError, match="violin_string"):
            wave(Violin.concert(), key, violin_string=wire)


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
def test_boundaries_and_silence(rate):
    v = Violin.concert()
    for k in (55, 69, 105):
        y = wave(v, k, sr=rate, length=0.083)
        assert len(y) == round(0.083 * rate) + round(v.release * rate)
        assert np.isfinite(y).all() and y[0] == y[-1] == 0.0 and abs(y).max() > 0.001
    assert not wave(v, vel=0.0, sr=rate).any()
    assert not wave(v, length=0.0, sr=rate).any()


def test_vibrato_does_not_change_fingering():
    v = Violin.concert(vibrato=0.43)
    np.testing.assert_array_equal(wave(v), wave(v, violin_string="A"))
    np.testing.assert_array_equal(wave(v, 68.95), wave(v, 68.95, violin_string="D"))
    v = replace(v, vibrato=0.0, bow_grain=0.0, bow_noise=0.0)
    # Compare energy ratios, not just level or a random phase.
    ratios = []
    for wire in ("G", "D", "A"):
        y = wave(v, violin_string=wire, length=1.5)[12000:20000]
        z = abs(np.fft.rfft(np.hanning(len(y)) * y))
        ratios.append(20 * np.log10(z[220 * np.arange(2, 11)] / z[220]))
    # Each fingering changes the balance across the first ten partials.
    assert np.median(np.ptp(ratios, axis=0)) > 2.0
    assert np.all(np.diff(np.mean(ratios, axis=1)) > 0.5)


def test_changes_within_slur_keep_midi_and_survive_roundtrip(tmp_path):
    a = Note(69, 0.5)
    b = a.param(violin_string="G")
    c = a.param(violin_string="A")
    line = cat(b, a, c.rebow(), Rest(0.25), a, b).slur().bow_dynamics([(0.0, -3.0), (0.5, 2.0), (1.0, -4.0)])
    v = Violin.concert(violin_string="D")
    s = Song(Track("solo", v)(line), tempo=[(0, 120.0), (1.0, 90.0)], sample_rate=16000).compile()
    first, second = bow_phrases(s.events, s.tempo_map(), fingerings=True)
    assert first.param("_violin_strings") == ("G", None, None, "A")
    assert second.param("_violin_strings") == (None, "G")
    times = np.array([0.0, 0.25, 0.4, 0.75])
    w = _weights(Voice(440, 69, 1.0, 0.6, dict(first.params)), "D", times)
    np.testing.assert_allclose(
        w, [[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], atol=1.0e-9
    )
    before = Song(Track("solo", Violin())(cat(a, a, a, Rest(0.25), a, a)), tempo=s.tempo, sample_rate=16000).compile()
    assert write_midi(s, tmp_path / "s.mid").read_bytes() == write_midi(before, tmp_path / "b.mid").read_bytes()
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)
    with pytest.raises(ValueError, match="common"):
        bow_phrases(s.events, s.tempo_map())


def test_motion_noise_and_velocity():
    v = Violin.concert(vibrato=0.0, bow_noise_seed=10)
    np.testing.assert_array_equal(wave(v), wave(v))
    assert not np.allclose(wave(v), wave(v, bow_grain=0))
    assert not np.allclose(wave(v), wave(v, bow_noise_seed=1))
    np.testing.assert_array_equal(wave(v, bow_noise=0.0), wave(v, bow_noise=0.0, bow_noise_seed=4))
    for k in (55, 63, 69, 78, 94):
        rms = [np.linalg.norm(wave(v, k, vel=a)) for a in (0.35, 0.5, 0.65, 0.9)]
        assert np.all(np.diff(rms) > 0.0)


def test_loud_bow_rises_and_releases_faster():
    t = np.arange(2500) / 1000.0
    quiet = envelope(t, 2.0, 0.12, 0.5, 0.35, 0.35)
    loud = envelope(t, 2.0, 0.12, 0.5, 0.9, 0.9)
    assert quiet[100] < 0.5 * loud[100] and quiet[1000] == loud[1000]
    assert quiet[2100] > loud[2100] and quiet[-1] < 0.001


def test_color_endpoints_are_distinct_and_continuous():
    v = Violin.concert()
    np.testing.assert_array_equal(wave(v), wave(replace(v, violin_color=0.0)))
    bright = replace(v, violin_color=1.0)
    assert bright == build_instrument(bright.to_spec())
    assert not np.allclose(wave(bright), wave(v))
    np.testing.assert_allclose(wave(bright), wave(replace(v, violin_color=0.9999999)), atol=1.0e-6)
    for bad in (None, False, -1.0, 1.01, np.inf, np.nan):
        with pytest.raises(ValueError):
            Violin.concert(violin_color=bad)
    with pytest.raises(ValueError):
        Violin(violin_color=1.0)
