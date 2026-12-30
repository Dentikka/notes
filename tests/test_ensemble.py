import numpy as np
import pytest
from notes import Bell, Note, Piano, Rest, Score, Song, Track, hit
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


@pytest.mark.parametrize("pickup", ["neck", "couple", "bridge"])
def test_chamber_rock_overrides(pickup):
    tracks = studio_ensemble(profile="chamber_rock", electric_pickup=pickup)
    assert tracks["drums"].instrument.wire_bloom == 1.
    assert tracks["bass"].instrument.stop_response == 1.
    assert tracks["piano"].instrument.frame_softness == 1.
    assert tracks["violin"].instrument.quiet_finger == .85
    assert tracks["cello"].instrument.finger_smoothing == 1.
    assert tracks["acoustic"].instrument.upper_touch == .75
    assert tracks["electric"].instrument.fret_contact == 1.
    custom = studio_ensemble(profile="chamber_rock", drive={"dynamics": .2},
                             piano=Piano.grand(damper_model="graded").to_spec(),
                             controls={"drums": {"snare_model": "club"}, "bass": {"stop_response": 0.}})
    assert custom["drums"].instrument.wire_bloom == 0.
    assert custom["bass"].instrument.stop_response == 0.
    assert custom["piano"].instrument.frame_softness == 0.
    assert custom["electric"].fx[0].dynamics == .2
    with pytest.raises(ValueError, match="profile"):
        studio_ensemble(profile="missing")


def test_defaults_and_invalid_profile():
    tracks = studio_ensemble()
    assert tracks["electric"].instrument.bridge_attack == 1.
    assert tracks["piano"].instrument.pedal_contact == 1.
    with pytest.raises(ValueError, match="graded"):
        studio_ensemble(piano=Piano().to_spec())


@pytest.mark.parametrize("pickup", ["bridge", "neck", "couple"])
def test_studio_profiles_keep_pickup_and_instrument_settings(pickup):
    tracks = studio_ensemble(electric_pickup=pickup, controls={
        "bass": {"fret_losses": [[3, 5]+[1.]*8]},
        "cello": {"bow_asymmetry": 1., "bow_build": .5},
        "drums": {"floor_rebound": .8},
        "violin": {"pressure_rise": .5},
    })
    lead = tracks["electric"].instrument
    assert lead.bridge_only == (pickup == "bridge")
    assert lead.neck_only == (pickup == "neck")
    assert lead.fret_excitation == float(pickup == "bridge")
    assert tracks["cello"].instrument.bow_build == .5
    assert tracks["drums"].instrument.floor_rebound == .8
    assert tracks["violin"].instrument.pressure_rise == .5
    assert len(tracks["bass"].instrument.fret_losses) == 1
    assert not studio_ensemble()["bass"].instrument.fret_losses
    with pytest.raises(ValueError, match="unknown ensemble track"):
        studio_ensemble(controls={"snare": {}})
    with pytest.raises(ValueError, match="electric_pickup"):
        studio_ensemble(electric_pickup="single")


def test_ensemble_motion_and_post_drive_gain():
    tracks = studio_ensemble(string_motion=.85, cello_tuning=(1., 2., 3., 4.),
                             electric_treble=((), (), (), (), (), (-1., -2., -3., -4.)),
                             drive=dict(input_db=-22., bias_tracking=-1.5), electric_fader=[(0, -4.)])
    assert tracks["cello"].instrument.open_vibrato == .15
    assert tracks["violin"].instrument.finger_drift == .85
    assert tracks["electric"].instrument.pick_treble[-1][0] == -1.
    assert tracks["electric"].fx[0].input_db == -22.
    assert tracks["electric"].fx[-1].points == (("0", -4.),)
    assert studio_ensemble()["electric"].fx[0].input_db == -35.


@pytest.mark.parametrize("workers,ceiling", [(1, 0.), (2, -22.)])
def test_synchronized_stems_reconstruct_master(workers, ceiling):
    a = Track('first', Bell(), pan=-.5)(Note(64, .4, .75))
    b = Track('last', Bell(), pan=.5)(Rest(.6)+Note(76, .25, .6))
    song = Song(a | b, bpm=60, sample_rate=16000, loudness=-24., ceiling=ceiling)
    original = song.render()
    result = song.render(workers=workers, keep_stems=True)
    assert original.stems is None and set(result.stems) == {'first', 'last'}
    assert (result.stats['limiter_db'] > 0) == (ceiling < 0)
    assert not np.any(result.stems['last'][:, :9000])
    np.testing.assert_array_equal(result.audio, original.audio)
    np.testing.assert_allclose(sum(result.stems.values()), result.audio, atol=1e-12)
    assert all(v.shape == result.audio.shape for v in result.stems.values())
