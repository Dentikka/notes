import runpy
from pathlib import Path

import numpy as np
import pytest
from notes import Cello, Note, Score, Song, Track, cat
from notes.engine import RenderContext, Voice, render_score
from notes.engine.bow_phrase import bow_phrases


@pytest.mark.parametrize(
    "filename,track,count,turns",
    [
        ("red_clay", "cello", 11, 6),
        ("glass_kite", "cello", 17, 16),
        ("glass_kite", "violin", 11, 10),
    ],
)
def test_score_keeps_turns_inside_named_slurs(monkeypatch, filename, track, count, turns):
    for key in ("NOTES_KITE_SEPARATE", "NOTES_KITE_ONSET", "NOTES_KITE_RELEASE", "NOTES_CLAY"):
        monkeypatch.delenv(key, raising=False)
    path = Path(__file__).parents[1] / "examples" / (filename + ".py")
    s = runpy.run_path(str(path))["song"].compile()
    strokes = bow_phrases(s.events_of(track), s.tempo_map(), fingerings=track == "violin")
    assert len(strokes) == count
    assert sum(len(e.param("_bow_turns", ())) for e in strokes) == turns
    if filename == "red_clay":
        assert {e.param("bow_end") for e in strokes} == {"ring", "lift", "stop"}


@pytest.mark.parametrize("rate", [8000, 24000, 44100])
@pytest.mark.parametrize("factory", [Cello.stopped, Cello.chamber])
def test_gesture_override(rate, factory):
    ctx = RenderContext(rate, 80)
    g = factory(bow_onset=1.0)

    def voice(inst, **kw):
        return inst.voice(Voice(165.0, 52, 1.0, 0.67, kw), ctx, np.random.default_rng(42))

    for mode, tail in [("stop", 0.18), ("lift", 0.48), ("ring", 0.82)]:
        assert g.release_time_for({"bow_end": mode}) == tail
        y = voice(g, bow_end=mode)
        assert len(y) == rate + round(rate * tail) and y[-1] == 0.0 and np.isfinite(y).all()
        before = voice(factory(bow_onset=1.0, release=tail, bow_release=1.0))
        if mode != "ring":
            np.testing.assert_array_equal(y, before)
        else:
            np.testing.assert_array_equal(y[: int(0.80 * rate)], before[: int(0.80 * rate)])
            assert not np.array_equal(y, before)


def test_bow_end_on_slur_only_changes_final_release():
    cello = Cello.stopped()
    line = cat([Note(55, 0.7, 0.72), Note(57, 0.75, 0.68)]).slur("part")

    def score(mode):
        return Song(Track("low", cello)(line.param(bow_end=mode)), sample_rate=16000, bpm=60, loudness=None).compile()

    s = score("ring")
    y = render_score(s).audio
    assert y.shape[1] > int(1.95 * 16000)
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)
    assert np.any(y[:, round(1.9 * 16000) :])
    assert len(s.events) == 2 and s.events[0].end == s.events[1].time
    for bad in ["bad", 1, False]:
        with pytest.raises(ValueError, match="bow_end"):
            render_score(score(bad))
