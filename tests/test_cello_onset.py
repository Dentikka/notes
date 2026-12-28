import numpy as np
import pytest
from notes import Cello, Note, Score, Song, Track, cat
from notes.engine import RenderContext, Voice, render_score


def play(amount, dur=1.0, legato=False):
    v = Voice(130.81, 48, dur, 0.65, {"legato": legato})
    return Cello.stopped(bow_onset=amount).voice(v, RenderContext(16000, 60.0), np.random.default_rng(42))


def test_cello_start():
    assert "bow_onset" not in Cello().to_spec()
    for bad in (-1.0, 1.1, True, np.nan, "1"):
        with pytest.raises(ValueError):
            Cello(bow_onset=bad)
    np.testing.assert_array_equal(play(0.0, legato=True), play(1.0, legato=True))
    a, b = play(0.0), play(1.0)
    assert np.linalg.norm(b[1600:3200]) < np.linalg.norm(a[1600:3200])
    assert np.linalg.norm(b[:400]) > np.linalg.norm(a[:400])
    for dur in (0.001, 0.02, 0.15, 0.46):
        x = play(1.0, dur)
        assert np.isfinite(x).all() and x[-1] == 0


def test_cello_slur_onset_roundtrip():
    line = cat([Note(49, 0.6, 0.7), Note(52, 0.4, 0.6)]).slur("phrase")
    s = Song(Track("low", Cello.chamber(bow_onset=0.85))(line), bpm=110, sample_rate=16000).compile()
    assert s.tracks[0].instrument["bow_onset"] == 0.85
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_end_of_bow_preserves_attack_and_register(rate):
    def sound(amount, dur=1.0, velocity=0.65):
        cello = Cello.stopped(bow_release=amount, release=0.82, bow_onset=1.0, vibrato=0.08)
        v = Voice(130.81, 48, dur, velocity, {})
        return cello.voice(v, RenderContext(rate, 90.0), np.random.default_rng(42))

    before = sound(0.0)
    after = sound(1.0)
    np.testing.assert_array_equal(before[: int(0.69 * rate)], after[: int(0.69 * rate)])
    assert np.linalg.norm(after[int(1.55 * rate) :]) > np.linalg.norm(before[int(1.55 * rate) :])
    assert not sound(1.0, velocity=0.0).any()
    for dur in (0.001, 0.02, 0.1, 0.4):
        y = sound(0.65, dur)
        assert np.isfinite(y).all() and y[-1] == 0.0


def test_cello_release_and_chamber_slur_roundtrip():
    assert "bow_release" not in Cello().to_spec()
    for bad in (-1.0, 1.1, True, np.nan, "1"):
        with pytest.raises(ValueError):
            Cello(bow_release=bad)
    m = cat([Note(49, 0.6, 0.7), Note(52, 0.4, 0.6)]).slur("phrase")
    s = Song(Track("low", Cello.chamber(bow_release=1.0, release=0.82))(m), sample_rate=16000).compile()
    assert s.tracks[0].instrument["bow_release"] == 1.0
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)
