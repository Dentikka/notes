import numpy as np
import pytest
from notes import ElectricGuitar, Note, Piano, Score, Song, Track, cat, place, revoice_rock_guitars, rock_guitar
from notes.engine import render_score


def song(track):
    return Song(track(cat(Note(69, .5), Note(71, .5), Note(72, 1.5))), bpm=120, sample_rate=24000,
                loudness=None, seed=852)


@pytest.mark.parametrize("measured", [False, True])
def test_trill_response_survives_phrase_planning(measured):
    from notes.rock import FretDynamics

    levels = FretDynamics((0.,)*8, (-3.,)*6+(0., 0.)) if measured else None
    track = rock_guitar("lead", trill_response=1., fret_levels=levels)
    notes = [Note(69+2*(i%2), .1, .7) for i in range(12)]
    notes[2] = notes[2].param(string=2)
    notes[3] = notes[3].param(fret_level_db=-2.)
    s = Song(track(cat(notes)), bpm=60, sample_rate=24000, seed=91).compile()
    assert [n.param("legato") for n in s.events] == [False]+[True]*11
    assert {n.param("string") for n in s.events} == {2}
    assert [n.param("fret_level_db") for n in s.events] == [None]*3+[-2.]+[None]*8
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)
    notes[6] = notes[6].param(pick_again=True)
    notes[8] = notes[8].param(hold=False)
    s = Song(track(cat(notes)), bpm=60).compile()
    assert not s.events[6].param("legato") and not s.events[9].param("legato")


def test_trill_planner_leaves_other_phrases_alone():
    with pytest.raises(ValueError, match="trill_response"):
        rock_guitar("g", "left", trill_response=1.)
    for pitch, interval, step, wire in [(69, 3, .1, 1), (69, 2, .4, 1), (55, 1, .1, 4)]:
        line = cat(*(Note(pitch+interval*(i%2), step, .8).param(string=wire) for i in range(9)))
        a, b = [Song(rock_guitar("g", trill_response=x)(line), bpm=60).compile() for x in (0., 1.)]
        assert a.events == b.events
    line = cat(*(Note(69+i%2, .1, .8).param(string=1 if i < 5 else 2) for i in range(10)))
    s = Song(rock_guitar("g", trill_response=1.)(line), bpm=60).compile()
    assert [n.param("string") for n in s.events] == [1]*5+[2]*5
    assert not s.events[5].param("legato")


@pytest.mark.parametrize("role,tight", [("lead", False), ("left", True), ("right", False)])
def test_drive_trim_does_not_change_fader(role, tight):
    a = rock_guitar("g", role, tight=tight)
    b = rock_guitar("g", role, tight=tight, drive_trim_db=-14.)
    before, after = [g.instrument.drive_stage if tight else g.fx[0] for g in (a, b)]
    assert after.input_db == pytest.approx(before.input_db-14.)
    assert after.trim_db == before.trim_db and a.gain == b.gain
    for bad in (False, -25., 1., np.nan):
        with pytest.raises(ValueError, match="drive_trim_db"):
            rock_guitar("g", role, tight=tight, drive_trim_db=bad)


def test_pick_rounding_reduces_attack_partials_only():
    from notes.engine import RenderContext, Voice, build_instrument

    base = rock_guitar("L", "left").instrument
    tuned = rock_guitar("L", "left", pick_rounding=1.).instrument
    assert "pick_rounding" not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, 1.1, -.1, np.nan):
        with pytest.raises((ValueError, TypeError)):
            rock_guitar("R", "right", pick_rounding=bad)
    with pytest.raises(ValueError, match="pick_rounding"):
        rock_guitar("solo", pick_rounding=.5)
    for params in ({}, {"palm_mute": True}, {"legato": True}):
        voice = Voice(110., 45, .45, .75, dict(string=5, **params))
        x, y = [m.voice(voice, RenderContext(24000, 90), np.random.default_rng(42)) for m in (base, tuned)]
        if params:
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_array_equal(x[3840:], y[3840:])
            a, b = [abs(np.fft.rfft(z[:1440]*np.hanning(1440), 24000)) for z in (x, y)]
            assert abs(a[110]-b[110]) < .01*a[110]
            assert np.linalg.norm(b[1200:2200]) < .75*np.linalg.norm(a[1200:2200])


def test_pick_decay_preserves_attack_and_muted_notes():
    from notes.engine import RenderContext, Voice, build_instrument

    base = rock_guitar("L", "left").instrument
    tuned = rock_guitar("L", "left", pick_decay=1.).instrument
    assert "pick_decay" not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, 1.1, -.1, np.nan):
        with pytest.raises((ValueError, TypeError)):
            rock_guitar("R", "right", pick_decay=bad)
    with pytest.raises(ValueError, match="pick_decay"):
        rock_guitar("solo", pick_decay=.5)
    for params in ({}, {"palm_mute": True}, {"legato": True}):
        voice = Voice(110., 45, .6, .75, dict(string=5, **params))
        x, y = [m.voice(voice, RenderContext(24000, 90), np.random.default_rng(42)) for m in (base, tuned)]
        if params:
            np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_array_equal(x[:480], y[:480])
            assert .39 < np.std(y[12000:14000])/np.std(x[12000:14000]) < .43


@pytest.mark.parametrize("tight", [False, True])
def test_rhythm_body_precedes_drive(tight):
    base = rock_guitar("L", "left", tight=tight)
    body = rock_guitar("L", "left", tight=tight, rhythm_body=.7)
    assert "rhythm_body" not in base.instrument.to_spec()
    pickup, mid, top, *rest = body.instrument.inserts()
    assert (pickup, *rest) == base.instrument.inserts()
    assert mid.gain_db == pytest.approx(6.3) and top.gain_db == -7.
    assert body.fx == base.fx
    chord = place([(0, Note(45, .35)), (.012, Note(52, .34))])
    s = Song(body(chord), sample_rate=24000, seed=82).compile()
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)
    for bad in (True, 1.1, -.1, np.nan):
        with pytest.raises((ValueError, TypeError)):
            rock_guitar("L", "left", rhythm_body=bad)
    with pytest.raises(ValueError, match="rhythm_body"):
        rock_guitar("solo", rhythm_body=1.)


def test_lead_compiles_to_portable_score(tmp_path):
    s = song(rock_guitar("lead")).compile()
    assert [e.param("legato") for e in s.events] == [False, True, True]
    assert len({e.param("string") for e in s.events}) == 1
    assert s.events[-1].param("expression_points")[-1][1] == .46
    assert s.events[-1].param("vibrato") > s.events[0].param("vibrato")
    assert song(rock_guitar("lead", style="ballad")).compile().events[-1].param("expression_points") is None
    path = tmp_path / "solo.json"
    s.to_json(path)
    y = render_score(s).audio
    np.testing.assert_array_equal(y, render_score(Score.from_json(path)).audio)
    trimmed = render_score(song(rock_guitar("lead", output_db=-6.)).compile()).audio
    n = min(y.shape[1], trimmed.shape[1])-1200
    np.testing.assert_allclose(trimmed[:, :n], y[:, :n]*10**(-6./20.), atol=1.e-6)


def test_fret_dynamics_fits_two_directions_and_preserves_explicit_controls():
    from notes.ears.pick_envelopes import fit_fret_dynamics

    rows = [(1, p, p+2, -1.) for p in range(64, 70)]+[(1, p+2, p, -3.) for p in range(64, 70)]
    profile = fit_fret_dynamics(rows)
    assert profile == fit_fret_dynamics(rows+rows[:3]*5)
    with pytest.raises(ValueError):
        fit_fret_dynamics(rows[:7])
    with pytest.raises(ValueError):
        rock_guitar("west", "left", fret_levels=profile)
    line = cat(Note(69, .5), Note(71, .5), Note(69, .5), Note(70, 1.).param(fret_level_db=-2.))
    track = rock_guitar("lead", fret_levels=profile)
    s = Song(track(line), bpm=100, sample_rate=24000).compile()
    assert s.tracks[0].instrument['match_fret_level']
    assert [n.param("fret_level_db") for n in s.events[1:]] == pytest.approx([-1., -3., -2.])
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)


def test_linked_chain_bounds_transfer_loss_but_keeps_touch_and_pick_resets():
    from notes.rock import FretDynamics

    levels = FretDynamics((0.,)*8, (-5.,)*6+(0., 0.))
    line = cat(*(Note(key, .5, vel).param(string=1) for key, vel in
                 [(74, .6), (73, .6), (72, .6), (71, .3)]))
    s = Song(rock_guitar("lead", fret_levels=levels)(line), bpm=100).compile()
    assert [n.param("fret_level_db") for n in s.events[1:]] == pytest.approx([-5., -2., -6.])
    assert levels.apply(s.events) == s.events
    tight = levels.apply(s.events, overwrite=True, max_drop_db=3.)
    assert [n.param("fret_level_db") for n in tight[1:]] == pytest.approx([-3., 0., -6.])
    with pytest.raises(ValueError):
        levels.apply(s.events[1:])


def test_independent_rock_settings_survive_revoicing_and_serialization():
    lead = Track("solo", ElectricGuitar(), pan=.1)
    rhythm = Track("west", ElectricGuitar(), pan=-.7)
    s = Song(lead(Note(71, 2)) | rhythm(Note(45, 2)), bpm=120).compile()
    roles = {"solo": "lead", "west": "left"}
    opts = {"solo": dict(partial_beats=1., tail_dynamics=.65),
            "west": dict(tight=True, pick_rounding=.6, tail_dynamics=.2, drive_trim_db=-10.)}
    out = revoice_rock_guitars(s, roles, track_options=opts)
    assert revoice_rock_guitars(s, roles) == revoice_rock_guitars(s, roles, track_options={})
    for name, role in roles.items():
        assert out.track(name) == rock_guitar(name, role, pan=s.track(name).pan, **opts[name]).spec()
    assert out.track("west").instrument["drive_stage"]["tail_dynamics"] == .2
    assert out.track("solo").fx[0]["tail_dynamics"] == .65
    assert out.track("solo").instrument["partial_beats"] == 1.
    assert "partial_beats" not in out.track("west").instrument
    assert Score.from_json(out.to_json()).to_json() == out.to_json()
    for bad in [{"ghost": {}}, {"west": {"pan": .8}}, {"solo": {"role": "right"}}, {"solo": None}]:
        with pytest.raises(ValueError, match="track_options"):
            revoice_rock_guitars(s, roles, track_options=bad)


def test_upgrading_leaves_non_guitar_parts_alone():
    piano = Track("keys", instrument=Piano())
    guitar = Track("solo", ElectricGuitar(), pan=-.25)
    line = place([(0, Note(69, .45).param(hold=False)), (.5, Note(71, 2).param(vibrato=.05))])
    s = Song(piano(Note(60, 2)) | guitar(line), bpm=120).compile()
    result = revoice_rock_guitars(s, {"solo": "lead"})
    assert result.track("keys") == s.track("keys")
    assert result.events_of("keys") == s.events_of("keys")
    assert result.track("solo").pan == -.25
    assert result.events_of("solo")[0].dur == s.events_of("solo")[0].dur
    assert result.events_of("solo")[1].param("vibrato") == .05
    assert s.track("solo").instrument["type"] == "electric_guitar"
    reset = revoice_rock_guitars(s, {"solo": "lead"}, reset_touch=True)
    assert reset.events_of("solo")[1].param("vibrato") == .175
    with pytest.raises(ValueError):
        revoice_rock_guitars(s, {"keys": "lead"})


def test_tight_rhythm_pan_is_downstream_of_amp(tmp_path):
    from dataclasses import replace

    def play(pan):
        strip = rock_guitar("west", "left", pan=pan, tight=True, dynamics=.65)
        assert strip.instrument.drive_stage.low_relief == 1.
        score = song(replace(strip, fx=strip.fx[:-1])).compile()
        path = tmp_path / "rhythm.json"
        score.to_json(path)
        return render_score(Score.from_json(path)).audio

    center, left = play(0.), play(-.8)
    n = min(center.shape[1], left.shape[1])-1200
    assert np.max(abs(center)) > .001
    for ch, level in enumerate((np.cos(.05*np.pi), np.sin(.05*np.pi))):
        np.testing.assert_allclose(left[ch, :n], center[0, :n]*np.sqrt(2)*level, atol=1e-6)
    with pytest.raises(ValueError, match="tight"):
        rock_guitar("lead", tight=True)


def test_power_chords_and_muting():
    assert rock_guitar("lead", dynamics=.6).fx[0].dynamics == .6
    assert rock_guitar("west", "left", dynamics=.75).fx[0].dynamics == .75
    phrase = place([(0, Note(40, .9)), (.025, Note(47, .83)), (1, Note(40, .2).param(palm_mute=True))])
    s = Song(rock_guitar("L", "left")(phrase) | rock_guitar("R", "right")(phrase)).compile()
    assert s.track("L").pan < 0 < s.track("R").pan
    for name in ("L", "R"):
        assert [e.param("string") for e in s.events_of(name)] == [6, 5, 6]
        assert s.events_of(name)[-1].param("palm_mute")
    with pytest.raises(ValueError, match="overlapping"):
        Song(rock_guitar("lead")(phrase)).compile()
    with pytest.raises(ValueError):
        rock_guitar("bad", "unknown")
