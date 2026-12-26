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


def test_secondary_losses_change_only_second_polarization_and_inherit_suffix():
    def render(weight, shared, secondary=()):
        return audio(BassGuitar(polarization=weight, partial_t60_scales=shared,
                                secondary_t60_scales=secondary, clank=0, pitch_attack=0))

    shared = (1.3, .7, 2.)
    replacement = (2., .7, 2.)
    first = render(0, shared)
    np.testing.assert_array_equal(first, render(0, shared, (2.,)))
    mixed = render(.2, shared, (2.,))
    expected = first + (render(.2, replacement) - render(0, replacement))
    np.testing.assert_allclose(mixed, expected, atol=1e-12)
    assert not np.array_equal(mixed, render(.2, shared))


def test_secondary_note_override_roundtrip_and_reset():
    bass = BassGuitar(secondary_t60_scales=(2.,))
    np.testing.assert_array_equal(audio(bass, {'secondary_t60_scales': []}), audio(BassGuitar()))
    with pytest.raises(ValueError):
        audio(bass, {'secondary_t60_scales': [0.]})
    score = Song(Track('bass', bass)(Note(33, .6, params={'secondary_t60_scales': [1., 3.]})),
                 sample_rate=8000, bpm=60).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
