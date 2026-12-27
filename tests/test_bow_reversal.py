import numpy as np
import pytest
from notes import Note, Song, Track, Violin
from notes.ears import bow_reversal
from notes.engine import render_score
from notes.engine.bow_turn import turn_curves


def signal(sr, brake, recovery, level, pause):
    t = np.arange(sr * 2) / sr
    v, r, _ = turn_curves([(1.0, brake, recovery, level, pause)], t)
    return np.sin(2 * np.pi * 440 * t) * v + np.cos(2 * np.pi * 440 * t) * r


@pytest.mark.parametrize("rate", [8000, 24000, 44100])
@pytest.mark.parametrize(
    ("brake", "recovery", "depth", "hold"), [(0.09, 0.145, -18.0, 0.0), (0.19, 0.084, -17.0, 0.12)]
)
def test_asymmetric_reversal_and_pause(rate, brake, recovery, depth, hold):
    x = signal(rate, brake, recovery, depth, hold)
    shape = bow_reversal(x, rate, start=0.6, end=1.4)
    assert shape is not None
    assert shape.center_s == pytest.approx(1.0, abs=0.002)
    assert shape.brake == pytest.approx(brake, abs=0.002)
    assert shape.recovery == pytest.approx(recovery, abs=0.002)
    assert shape.pause == pytest.approx(hold, abs=0.001)
    assert shape.residual_db == pytest.approx(depth, abs=0.12)
    assert shape.error_db < 0.12
    scaled = bow_reversal(0.35 * x, rate, start=0.6, end=1.4)
    assert scaled.params() == pytest.approx(shape.params(), abs=0.0001)


def test_render_keeps_boundary_on_original_tempo_map():
    x = signal(24000, 0.095, 0.135, -14.0, 0.05)
    shape = bow_reversal(x, 24000, start=0.65, end=1.35)
    melody = (Note(65, 1, 0.6) + Note(67, 1, 0.62)).rebow(**shape.params())
    score = Song(
        Track("part", Violin.concert(bow_texture=0.86))(melody), tempo=[(0, 100), (0.5, 128)], sample_rate=24000
    ).compile()
    assert [n.time for n in score.events] == [0, 1]
    result = render_score(score, workers=1)
    assert np.isfinite(result.audio).all() and np.std(result.audio) > 1.0e-4


def test_reversal_requires_supported_dip_and_steady_material():
    wave = np.sin(2 * np.pi * 440 * np.arange(16000) / 8000)
    assert bow_reversal(wave, 8000, start=0.7, end=1.3) is None
    for bounds in [(0.1, 1.0), (0.9, 1.9), (1.0, 1.0), (0.7, 0.703), (1.0, np.nan)]:
        with pytest.raises(ValueError):
            bow_reversal(wave, 8000, start=bounds[0], end=bounds[1])
    for x in (wave * 0, np.stack([wave, wave]), np.full_like(wave, np.nan), wave * (np.arange(len(wave)) > 8000)):
        with pytest.raises(ValueError):
            bow_reversal(x, 8000, start=0.7, end=1.3)
