import numpy as np
import pytest
from notes import BassGuitar, Note, Song, Track
from notes.engine import RenderContext, Voice, render_score
from notes.engine.instruments import strings
from notes.ir import Score


def audio(instrument, params=None):
    return instrument.voice(Voice(55., 33., 1., .7, params or {}),
                            RenderContext(8000, 60), np.random.default_rng(17))


def test_pickup_control_and_override_survive_score_json():
    changed = audio(BassGuitar(pickup_position=.17))
    assert np.isfinite(changed).all()
    assert not np.array_equal(changed, audio(BassGuitar()))
    assert np.array_equal(changed, audio(BassGuitar(), {'pickup_position': .17}))
    score = Song(Track('bass', BassGuitar(pickup_position=.17))(
        Note(33, dur=.4, params={'pickup_position': .27})), sample_rate=8000, bpm=60).compile()
    assert np.array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


def test_pickup_geometry_changes_h5_null_without_changing_excitation(monkeypatch):
    def carrier(freq, n, sr, rng, **kwargs):
        t = np.arange(n)/sr
        return np.sin(2*np.pi*freq*t)+np.sin(2*np.pi*5*freq*t)

    monkeypatch.setattr(strings, 'steel_string', carrier)
    ctx = RenderContext(8000, 60)
    v = Voice(50., 31., 2., .7, {})
    amplitudes = []
    for position in [.2, .17]:
        y = BassGuitar(pickup_position=position, clank=0, pitch_attack=0).voice(
            v, ctx, np.random.default_rng(17))[8000:16000]
        # Integer-period control, measured after the readout's zero-padded edge.
        spectrum = np.abs(np.fft.rfft(y))
        amplitudes.append(spectrum[250]/spectrum[50])
    assert amplitudes[0] < 1e-10
    assert amplitudes[1] > .8


@pytest.mark.parametrize('value', [0., -.1, .501, float('nan'), float('inf'), True, None])
def test_invalid_pickup_positions_rejected_at_constructor_and_note(value):
    with pytest.raises(ValueError, match='pickup_position'):
        BassGuitar(pickup_position=value)
    with pytest.raises(ValueError, match='pickup_position'):
        audio(BassGuitar(), {'pickup_position': value})


@pytest.mark.parametrize('position', [.01, .5])
def test_valid_pickup_boundaries(position):
    assert np.isfinite(audio(BassGuitar(pickup_position=position))).all()
