import numpy as np
import pytest
from notes import Cello, Note, Score, Song, Track, cat
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.bow_phrase import bow_phrases


def tone(name, key=60):
    inst = Cello.stopped(cello_string=name)
    voice = Voice(440.0 * 2 ** ((key - 69) / 12), key, 0.64, 0.65, {})
    return inst.voice(voice, RenderContext(24000, 90), np.random.default_rng(42))


def test_select_string_without_changing_written_pitch():
    assert "cello_string" not in Cello.stopped().to_spec()
    source = Cello.chamber(cello_string="D")
    assert build_instrument(source.to_spec()) == source
    a, d = tone("A"), tone("D")
    np.testing.assert_array_equal(tone("auto"), a)
    np.testing.assert_array_equal(tone("auto", 56), tone("D", 56))
    assert np.linalg.norm(d - a) > 0.03 * np.linalg.norm(a)
    assert abs(20 * np.log10(np.linalg.norm(d) / np.linalg.norm(a))) < 0.5
    with pytest.raises(ValueError, match="cello_string"):
        tone("A", 56)
    with pytest.raises(ValueError, match="cello_string"):
        tone("E")


@pytest.mark.parametrize("model", [Cello.stopped, Cello.chamber])
def test_one_bow_changes_string_and_returns_to_default(model):
    a = Note(60, 0.5)
    line = cat(a, a.param(cello_string="A").rebow(), a).slur("solo")
    inst = model(cello_string="D", vibrato=0.093, bow_onset=1.0, bow_release=1.0)
    score = Song(Track("part", inst)(line), bpm=60, seed=71, sample_rate=16000, loudness=None).compile()
    (single,) = bow_phrases(score.events_of("part"), score.tempo_map(), cello_fingerings=True)
    assert single.param("_cello_strings") == (None, "A", "A", None)
    assert len(single.param("_bow_turns")) == 1
    x = render_score(score).audio
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x, render_score(Score.from_json(score.to_json())).audio)
    other = Song(
        Track("part", inst)(cat(a, a.rebow(), a).slur("solo")), bpm=60, seed=71, sample_rate=16000, loudness=None
    )
    y = render_score(other.compile()).audio
    np.testing.assert_allclose(x[:, :6800], y[:, :6800], atol=1.0e-7)
    assert np.linalg.norm(x[:, 9000:15000] - y[:, 9000:15000]) > 1.0e-4
    np.testing.assert_allclose(x[:, 18000:], y[:, 18000:], atol=1.0e-7)
