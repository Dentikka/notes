import numpy as np
import pytest
from notes import Note, Piano, Score, Song, Track, hit
from notes.engine import render_score
from notes.ensemble import studio_ensemble


def test_studio_lineup_roundtrip_without_calibration_files():
    tracks = studio_ensemble(
        piano=Piano.grand(damper_model="graded").to_spec(),
        violin=((69, .65, -2., 1.),),
        cello={"D": ((50, .5, 1., -2.),)},
        electric=(((0., .95),), (), (), (), (), ()),
        acoustic=(.00003,)*6,
        bass=(.00007,)*4,
        pedal=((0, 1.), (.35, 0.)),
    )
    assert all(isinstance(t, Track) and t.name == n for n, t in tracks.items())
    assert tracks["electric"].instrument.bridge_attack == 0.
    music = tracks["drums"](hit("snare", .15, .55))
    for name, pitch in zip(("piano", "violin", "cello", "electric", "acoustic", "bass"),
                           (60, 69, 50, 64, 59, 38), strict=True):
        music |= tracks[name](Note(pitch, .25, .6))
    score = Song(music, sample_rate=24000, seed=111, loudness=None).compile()
    assert len(score.tracks) == 7
    replay = Score.from_json(score.to_json())
    original = render_score(score).audio
    assert np.isfinite(original).all() and np.any(original)
    np.testing.assert_array_equal(render_score(replay).audio, original)


def test_defaults_and_invalid_profile():
    tracks = studio_ensemble()
    assert tracks["electric"].instrument.bridge_attack == 1.
    assert tracks["piano"].instrument.pedal_contact == 1.
    with pytest.raises(ValueError, match="graded"):
        studio_ensemble(piano=Piano().to_spec())
