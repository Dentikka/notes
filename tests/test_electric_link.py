from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Score, SingleCoilGuitar, Song, Track, place
from notes.engine import RenderContext, build_instrument
from notes.engine.mixer import _render_track
from notes.engine.steel_link import LinkedPluck, Stop

BASE = SingleCoilGuitar.flex_pick(amplified=False)
LIVE = replace(BASE, linked_stops=True)


def score(model, notes, rate=24000):
    return Song(Track("lead", model)(place(notes)), bpm=60, sample_rate=rate, loudness=None, seed=315).compile()


def stem(s):
    return _render_track(s, "lead")[1]


def test_trill_response_respects_explicit_levels_and_pick_resets():
    base = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True)
    kit = replace(base, trill_response=1.)
    assert "trill_response" not in base.to_spec()
    assert build_instrument(kit.to_spec()) == kit
    with pytest.raises(ValueError, match="trill_response"):
        replace(BASE, trill_response=.5)
    for bad in (True, np.nan, 1.1, -.1):
        with pytest.raises(ValueError, match="trill_response"):
            replace(base, trill_response=bad)

    def compare(interval=2, reset=20, explicit=False, step=.1, wire=1):
        events = []
        for i in range(10):
            key = 69 if wire == 1 else 55
            note = Note(key+interval*(i%2), step, .75).param(string=wire, legato=bool(i%reset))
            if explicit and i:
                note = note.param(fret_level_db=-1.)
            events.append((i*step, note))
        return [stem(score(g, events)) for g in (base, kit)]

    a, b = compare()
    np.testing.assert_array_equal(a[:, :7200], b[:, :7200])
    assert np.linalg.norm(b[:, 19200:]) < np.linalg.norm(a[:, 19200:])
    for opts in (dict(interval=3), dict(reset=3), dict(explicit=True), dict(step=.3), dict(wire=4)):
        np.testing.assert_array_equal(*compare(**opts))


def test_fret_colour_only_affects_linked_plain_strings():
    base = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True, plain_response=1., fret_contact=1.)
    model = replace(base, fret_colour=1.)
    assert "fret_colour" not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    for opts in (dict(bridge_only=True), dict(neck_only=True), dict(linked_stops=False)):
        with pytest.raises(ValueError, match="fret_colour"):
            replace(base, fret_contact=0., plain_response=0., fret_colour=1., **opts)
    for invalid in (-.1, 1.1, np.nan, True):
        with pytest.raises(ValueError, match="fret_colour"):
            replace(base, fret_colour=invalid)
    for wire, key, step, linked in [(1, 74, 2, True), (2, 67, -2, True), (4, 56, 1, True), (1, 74, -1, False)]:
        part = [(0, Note(key, .3, .7).param(string=wire)),
                (.3, Note(key+step, .7, .7).param(string=wire, legato=linked))]
        a, b = [stem(score(g, part)) for g in (base, model)]
        np.testing.assert_array_equal(a[:, :7200], b[:, :7200])
        assert np.isfinite(b).all()
        assert np.array_equal(a, b) == (wire > 3 or not linked)


def test_plain_response_only_on_picked_dual_plain_strings():
    base = SingleCoilGuitar.dual_pick(amplified=False, length_loss=1.)
    model = replace(base, plain_response=1.)
    assert "plain_response" not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    for bad in (True, np.nan, 1.1, -.1):
        with pytest.raises(ValueError, match="plain_response"):
            replace(base, plain_response=bad)
    for other in (LIVE, replace(base, neck_only=True), replace(base, bridge_only=True)):
        with pytest.raises(ValueError, match="plain_response"):
            replace(other, plain_response=.5)
    for wire, key, legato in [(4, 56, False), (1, 76, True), (1, 76, False), (3, 60, False)]:
        part = [(0, Note(key, .85, .75).param(string=wire, legato=legato, pick_hardness=.38))]
        a, b = [stem(score(g, part)) for g in (base, model)]
        if wire > 3 or legato:
            np.testing.assert_array_equal(a, b)
        else:
            assert np.linalg.norm(b[:, 14400:]) < np.linalg.norm(a[:, 14400:])


@pytest.mark.parametrize("rate", [16000, 24000, 44100])
def test_fret_contact_only_shapes_linked_notes(rate):
    base = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True)
    model = replace(base, fret_contact=1.)
    assert "fret_contact" not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    part = [(0, Note(69, .3, .75).param(string=1)), (.3, Note(71, .3, .75).param(string=1))]
    np.testing.assert_array_equal(stem(score(base, part, rate)), stem(score(model, part, rate)))
    part[1] = (.3, Note(71, .3, .75).param(string=1, legato=True))
    part.append((.6, Note(69, .008, .7).param(string=1, legato=True)))
    a = stem(score(base, part, rate))
    b = stem(score(model, part, rate))
    np.testing.assert_array_equal(a[:, :rate//4], b[:, :rate//4])
    assert np.isfinite(b).all() and np.linalg.norm(a-b) > 0.
    np.testing.assert_array_equal(b, stem(score(model, part, rate)))


@pytest.mark.parametrize("descending", [True, False])
def test_neck_contact_preserves_low_modes_and_plain_treble(descending):
    from notes.engine.dual_pickup import fret_damping

    hz = np.array([82., 164., 410., 1600., 6000.])
    for wire in range(6):
        baseline = fret_damping(wire, hz, descending)
        neck = fret_damping(wire, hz, descending, neck_only=True)
        np.testing.assert_array_equal(neck[[0, 1, 2, 4]], baseline[[0, 1, 2, 4]])
        if wire < 2:
            np.testing.assert_array_equal(neck, baseline)
        else:
            assert neck[3] > baseline[3]


def test_fret_contact_controls():
    base = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True)
    for bad in (True, -.1, 1.1, np.nan):
        with pytest.raises((TypeError, ValueError)):
            replace(base, fret_contact=bad)
    for invalid in (LIVE, replace(base, linked_stops=False)):
        with pytest.raises(ValueError, match="fret_contact"):
            replace(invalid, fret_contact=.4)


@pytest.mark.parametrize("rate", [16000, 24000, 44100])
@pytest.mark.parametrize("wide", [True, False])
def test_gap_and_chain(rate, wide):
    g = SingleCoilGuitar.flex_pick(amplified=False, wide=wide, wire_response=1.0, pick_return=0.24)
    model = replace(g, linked_stops=True)
    part = [
        (0, Note(57, 0.23, 0.7).param(string=3)),
        (0.25, Note(59, 0.17, 0.7).param(string=3, legato=True)),
        (0.42, Note(56, 0.25, 0.6).param(string=3, legato=True)),
    ]
    s = score(model, part, rate)
    a = stem(score(g, part, rate))
    b = stem(s)
    at = rate // 4
    np.testing.assert_array_equal(a[:, : at - rate // 25], b[:, : at - rate // 25])
    span = slice(at - rate // 500, at + rate // 500)
    assert np.linalg.norm(b[:, span]) > np.linalg.norm(a[:, span])
    assert s.events == score(g, part, rate).events
    assert np.isfinite(b).all()
    np.testing.assert_array_equal(b, stem(Score.from_json(s.to_json())))


def test_plain_string_decay_preserves_fundamental_and_other_strings():
    base = SingleCoilGuitar.wide_pick(amplified=False, pick_noise=0., polarization=0.)
    tuned = replace(base, wide_decay=1.)
    assert 'wide_decay' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    with pytest.raises(ValueError, match='wide_decay'):
        SingleCoilGuitar.dual_pick(wide_decay=.5)
    for bad in (True, 1.1, -.1, np.nan):
        with pytest.raises(ValueError, match='wide_decay'):
            replace(base, wide_decay=bad)
    low = [(0, Note(52, .6, .75).param(string=4))]
    np.testing.assert_array_equal(stem(score(base, low)), stem(score(tuned, low)))
    high = [(0, Note(69, .6, .75).param(string=1))]
    power = []
    for model in (base, tuned):
        wave = stem(score(model, high))[0, 4800:9600]
        power.append(np.abs(np.fft.rfft(wave*np.hanning(len(wave))))**2)
    a, b = power
    assert b[83:94].sum() == pytest.approx(a[83:94].sum(), rel=.001)
    assert b[171:183].sum() < a[171:183].sum()
    assert b[430:455].sum() > a[430:455].sum()


def test_mode_beating_keeps_polarization_through_bends_and_stops():
    base = SingleCoilGuitar.wide_pick(amplified=False, linked_stops=True)
    model = replace(base, mode_beating=1.)
    assert 'mode_beating' not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    for bad in (-1., True, 1.1, np.nan):
        with pytest.raises(ValueError, match='mode_beating'):
            replace(base, mode_beating=bad)
    ctx = RenderContext(24000, 60.)
    a, b = Stop(4200, 170, .7), Stop(4200, 170, .75)
    v = LinkedPluck(220., 57., .22, .7, dict(string=3, bend=.6, bend_time=.11), outgoing=a)
    w = LinkedPluck(246.94165, 59., .22, .75, dict(string=3, legato=True), incoming=a, outgoing=b)
    model.voice(v, ctx, np.random.default_rng(16))
    model.voice(w, ctx, np.random.default_rng(37))
    assert len(a.electric_modes) >= 8
    for k in range(8):
        split = a.electric_modes[k][2]
        assert 0. < abs(split-1.) <= .004501 and b.electric_modes[k][2] == split
    part = [(0, Note(59, .5, .7).param(string=3))]
    assert not np.array_equal(stem(score(base, part)), stem(score(model, part)))
    np.testing.assert_array_equal(stem(score(replace(base, polarization=0.), part)),
                                  stem(score(replace(model, polarization=0.), part)))


def test_fret_response_only_changes_linked_notes():
    base = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True)
    model = replace(base, fret_response=1.)
    assert "fret_response" not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    with pytest.raises(ValueError, match="fret_response"):
        replace(model, linked_stops=False)
    with pytest.raises(ValueError, match="fret_response"):
        replace(LIVE, fret_response=.7)
    for bad in (-1., True, 1.1, np.nan, (1.,), (.4, np.nan), (0., 0., 1.)):
        with pytest.raises(ValueError, match="fret_response"):
            replace(model, fret_response=bad)
    first = Note(59, .25, .75).param(string=3)
    for second, active in [(61, True), (57, True), (59, False)]:
        part = [(0, first), (.25, Note(second, .24, .75).param(string=3, legato=True))]
        x, y = [stem(score(inst, part)) for inst in (base, model)]
        np.testing.assert_array_equal(x[:, :5900], y[:, :5900])
        assert np.isfinite(y).all() and np.array_equal(x, y) != active
        up = score(replace(model, fret_response=(1., 0.)), part)
        np.testing.assert_array_equal(stem(Score.from_json(up.to_json())), y if second > 59 else x)
    picked = [(0, first), (.25, Note(61, .24, .75).param(string=3))]
    np.testing.assert_array_equal(stem(score(base, picked)), stem(score(model, picked)))


def test_fret_excitation_is_specific_to_gesture_and_string():
    base = SingleCoilGuitar.dual_pick(amplified=False, bridge_only=True, linked_stops=True,
                                     bridge_profile="warm", fret_response=1.)
    assert "fret_excitation" not in base.to_spec()
    model = replace(base, fret_excitation=1.)
    assert build_instrument(model.to_spec()) == model
    for opts in (dict(linked_stops=False), dict(bridge_profile="standard"), dict(fret_excitation=np.nan)):
        with pytest.raises(ValueError, match="fret_excitation"):
            replace(model, **opts)
    for wire, a, b, active in ((1, 76, 74, True), (1, 67, 65, False), (2, 70, 72, False),
                               (3, 60, 62, False), (4, 57, 59, True), (6, 48, 46, False)):
        notes = [(0, Note(a, .25, .75).param(string=wire)),
                 (.25, Note(b, .23, .75).param(string=wire, legato=True))]
        plain, changed = [stem(score(g, notes)) for g in (base, model)]
        np.testing.assert_array_equal(plain[:, :5900], changed[:, :5900])
        assert np.array_equal(plain, changed) != active
    np.testing.assert_array_equal(stem(score(model, notes)), stem(Score.from_json(score(model, notes).to_json())))


def test_pull_off_level_changes_only_linked_descents():
    base = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True)
    live = replace(base, pull_off_level=1.)
    assert "pull_off_level" not in base.to_spec()
    assert build_instrument(live.to_spec()) == live
    for opts in (dict(linked_stops=False), dict(pull_off_level=1.1), dict(pull_off_level=np.nan)):
        with pytest.raises(ValueError, match="pull_off_level"):
            replace(live, **opts)
    for start, end, wire, legato, sign in [(80, 78, 1, True, -1), (44, 42, 6, True, 1),
                                            (76, 78, 1, True, 0), (80, 78, 1, False, 0)]:
        notes = [(0, Note(start, .35, .75).param(string=wire)),
                 (.35, Note(end, .3, .75).param(string=wire, legato=legato))]
        x, y = [stem(score(g, notes)) for g in (base, live)]
        np.testing.assert_array_equal(x[:, :8100], y[:, :8100])
        if not sign:
            np.testing.assert_array_equal(x, y)
        else:
            assert sign*(np.linalg.norm(y[:, 9000:])-np.linalg.norm(x[:, 9000:])) > 0
            np.testing.assert_array_equal(stem(Score.from_json(score(live, notes).to_json())), y)


def test_measured_fret_level_replaces_relative_target():
    from notes.ears.pick_envelopes import fit_fret_level

    wave = np.r_[np.ones(1200), .5*np.ones(1200)]
    db = fit_fret_level(wave, 12000, .1)
    assert db == pytest.approx(-6.0206, abs=.0001)
    for bad in (wave*0., np.stack([wave, wave]), wave*np.nan):
        with pytest.raises(ValueError):
            fit_fret_level(bad, 12000, .1)
    g = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True)
    def series(level):
        return [(0, Note(79, .35, .75).param(string=1)),
                (.35, Note(76, .3, .75).param(string=1, legato=True, fret_level_db=level))]
    baseline = stem(score(g, series(0.)))
    measured = stem(score(g, series(db)))
    np.testing.assert_array_equal(measured, stem(score(replace(g, pull_off_level=1.), series(db))))
    np.testing.assert_allclose(measured[:, 9600:], baseline[:, 9600:]*.5, atol=1e-8)
    for bad in (-25., 7., np.nan):
        with pytest.raises(ValueError, match="fret_level_db"):
            stem(score(g, series(bad)))
    with pytest.raises(ValueError, match="incoming linked"):
        stem(score(g, series(db)[1:]))


def test_finger_energy_and_polarity():
    from notes.engine.dual_pickup import fret_excitation

    h = np.arange(1., 40.)
    g = (-1.)**h/h
    for wire, interval in ((0, -2.), (5, 2.)):
        y = fret_excitation(g, wire, h, interval, 1., 2.)
        np.testing.assert_array_equal(np.sign(y), np.sign(g))
        assert np.linalg.norm(y) == pytest.approx(np.linalg.norm(g))
        assert abs(y[4]/y[0]) > abs(g[4]/g[0])


def test_fret_gain_preserves_polarity_and_norm():
    from notes.engine.dual_pickup import fret_gains

    h = np.arange(1., 57.)
    source = (-1.)**h / h
    for ratio in (1., 2., 4.):
        for interval in (-12., -2., 1., 3., 12.):
            gain = fret_gains(source, h, ratio, interval, 1.)
            np.testing.assert_array_equal(np.sign(source), np.sign(gain))
            assert np.linalg.norm(gain) == pytest.approx(np.linalg.norm(source))


def test_polarization_transfer():
    ctx = RenderContext(24000, 60.0)
    link = Stop(6000, 180, 0.7)
    a = LinkedPluck(220.0, 57.0, 0.24, 0.7, dict(string=3, bend=0.8, bend_time=0.14), outgoing=link)
    first = LIVE.voice(a, ctx, np.random.default_rng(42))
    assert link.rms > 0 and link.previous_pitch == 57 and first[6179] == 0.0
    assert len(link.electric_modes) > 9
    b = LinkedPluck(246.94165, 59.0, 0.19, 0.7, dict(string=3, legato=True), incoming=link)
    lead, x = LIVE.voice_with_lead(b, ctx, np.random.default_rng(52))
    assert lead is None
    other = replace(link, electric_modes={k: (p, s + np.pi, r) for k, (p, s, r) in link.electric_modes.items()})
    y = LIVE.voice(replace(b, incoming=other), ctx, np.random.default_rng(52))
    assert np.linalg.norm(x - y) > 0.01 * np.linalg.norm(x)


def test_boundaries_and_compatibility():
    assert "linked_stops" not in BASE.to_spec()
    assert build_instrument(LIVE.to_spec()) == LIVE
    for g in (SingleCoilGuitar(), SingleCoilGuitar.nickel_neck(), replace(BASE, damp_replucks=False)):
        with pytest.raises(ValueError, match="linked_stops"):
            replace(g, linked_stops=True)
    a = Note(57, 0.2, 0.7).param(string=3)
    b = Note(59, 0.2, 0.7).param(string=3, legato=True)
    for first, t, second in [
        (a, 0.24, b),
        (a, 0.2, Note(59, 0.2, 0.7).param(string=3, legato=False)),
        (a, 0.2, Note(59, 0.2, 0.7).param(string=2, legato=True)),
        (a, 0.2, b.param(palm_mute=True)),
        (a.param(palm_mute=True), 0.2, b),
        (a, 0.2, a.param(legato=True)),
        (a, 0.2, b.param(damp_strings=(3,))),
    ]:
        notes = [(0, first), (t, second)]
        np.testing.assert_array_equal(stem(score(BASE, notes)), stem(score(LIVE, notes)))
