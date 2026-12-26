import numpy as np
import pytest
from notes import BassGuitar, Note, Song, Track
from notes.engine import RenderContext, Voice, render_score
from notes.ir import Score


def audio(instrument, params=None):
    return instrument.voice(Voice(55., 33., 1., .7, params or {}),
                            RenderContext(8000, 60), np.random.default_rng(17))


def test_bass_modal_controls_reach_voice_and_per_note_override():
    old = audio(BassGuitar())
    changed = audio(BassGuitar(partial_t60_scales=(2.8,)))
    assert np.isfinite(changed).all() and not np.array_equal(old, changed)
    assert np.array_equal(changed, audio(BassGuitar(), {'partial_t60_scales': [2.8]}))
    assert np.array_equal(old, audio(BassGuitar(partial_t60_scales=())))


def test_bass_modal_controls_survive_normal_score_json():
    score = Song(Track('bass', BassGuitar(partial_t60_scales=(2.8,)))(Note(33, dur=.4)),
                 sample_rate=8000, bpm=60).compile()
    assert np.array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


@pytest.mark.parametrize('value', [(0.,), (-1.,), (float('nan'),), (True,)])
def test_invalid_bass_modal_losses_rejected(value):
    with pytest.raises(ValueError):
        BassGuitar(partial_t60_scales=value)
