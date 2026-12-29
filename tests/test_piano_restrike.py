from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from notes import Note, Piano, Song, Track, place
from notes.engine import RenderContext, build_instrument
from notes.engine.dampers import graded_curves
from notes.engine.grand import action
from notes.engine.hammer import _felt_force, struck_string
from notes.engine.mixer import _render_track
from notes.engine.restrike import PianoVoice, Strike, strikes
from notes.ir import Score

RATE = 16000
CLOCK = SimpleNamespace(seconds=float)
SOURCE = Piano.grand(register_model="balanced", damper_model="graded", sustain=0.66)
LIVE = replace(SOURCE, restrike=1.0, repetition_damping=1.0)


def score(p, notes, marks=()):
    return Song(
        Track("p", p, sustain_pedal=marks)(place(notes)),
        tempo=[(0, 60), (0.2, 120)],
        loudness=None,
        sample_rate=RATE,
        seed=211,
    ).compile()


def stem(s):
    return _render_track(s, "p")[1]


def test_separated_repetition_builds_without_moving_the_beat():
    model = replace(SOURCE, repeat_touch=1.)
    assert "repeat_touch" not in SOURCE.to_spec()
    assert build_instrument(model.to_spec()) == model
    pair = [(0, Note(62, .2, .14)), (.64, Note(62, .24, .14))]
    ref, updated = (score(p, pair) for p in (SOURCE, model))
    assert ref.events == updated.events
    a, b = stem(ref), stem(updated)
    onset = round(updated.tempo_map().seconds(pair[1][0])*RATE)
    np.testing.assert_array_equal(a[:, :onset], b[:, :onset])
    assert np.linalg.norm(b[:, onset:onset+1400]) > np.linalg.norm(a[:, onset:onset+1400])
    np.testing.assert_array_equal(b, stem(Score.from_json(updated.to_json())))
    for note in (Note(62, .24, .14).param(hammer_speed=.9), Note(62, .24, .6), Note(61, .24, .14)):
        notes = [pair[0], (.64, note)]
        np.testing.assert_array_equal(stem(score(SOURCE, notes)), stem(score(model, notes)))


def test_repeat_touch_respects_reset_ties_and_long_rests():
    with pytest.raises(ValueError, match="repeat_touch"):
        Piano.grand(repeat_touch=1.)
    for bad in (True, np.nan, np.inf, -.01, 1.01):
        with pytest.raises(ValueError, match="repeat_touch"):
            replace(SOURCE, repeat_touch=bad)
    for t, gate in ((0., .1), (.15, .16), (.2, .2), (.18, .13), (1.2, .1)):
        events = [SimpleNamespace(time=s, end=s+gate, pitch=62, vel=.2) for s in (0., t)]
        a = strikes(events, CLOCK, RATE, 0., reset=1.)
        b = strikes(events, CLOCK, RATE, 0., reset=1., repeat_touch=1.)
        assert b[0].travel == 1. and b[1].travel == a[1].travel


def test_repeat_touch_distinguishes_trills_and_lower_accompaniment():
    def travel(pitch, time, velocity=.2):
        events = [SimpleNamespace(time=t, end=t+.16, pitch=p, vel=v)
                  for t, p, v in [(0., 62, .2), (time, pitch, velocity), (.5, 62, .2)]]
        return strikes(events, CLOCK, RATE, 0., repeat_touch=1.)[2].travel

    for pitch in (60, 61, 63, 64):
        assert travel(pitch, .25) == 1.
        assert travel(pitch, .0) > 1.
        assert travel(pitch, .25, 0.) > 1.
    assert travel(38, .25) > 1.


def test_rapid_touch_is_causal_and_recovers_inside_a_run():
    def speeds(times, vel=.17, pitch=62, gate=.045):
        events = [SimpleNamespace(time=t, end=t+gate, pitch=pitch, vel=vel) for t in times]
        plan = strikes(events, CLOCK, RATE, 0., rapid_touch=1.)
        return np.array([s.travel for s in plan.values()])

    times = np.arange(12) * .1
    speed = speeds(times)
    np.testing.assert_array_equal(speed[:7], speeds(times[:7]))
    assert np.all(speed[:2] == 1.) and speed.min() > 0.
    assert speed[2] < .5 and speed[-1] > speed[2]+.2
    for step in (.08, .09, .10, .11, .12, .13):
        long_run = speeds(np.arange(36)*step, gate=step/2)
        assert np.ptp(long_run[-8:]) < .001
    assert speeds([0., .24, .48], gate=.12)[2] > 1.
    assert speeds([0., .9, 1.])[2] == 1.
    assert speeds([0., .03, .13])[2] == 1.
    for opts in (dict(vel=.65), dict(pitch=96), dict(gate=.11)):
        assert np.all(speeds(times, **opts) == 1.)
    trilling = [SimpleNamespace(time=j*.05, end=j*.05+.04, pitch=62+j%2, vel=.16) for j in range(12)]
    assert all(s.travel == 1. for s in strikes(trilling, CLOCK, RATE, 0., rapid_touch=1.).values())


def test_forte_reset_requires_consecutive_loud_dry_strokes():
    def run(times, vel=.86, duration=.08, pedal=()):
        notes = [SimpleNamespace(time=t, end=t+duration, pitch=k, vel=vel) for t, k in times]
        plan = strikes(notes, CLOCK, RATE, 0., forte_reset=1., sustain_pedal=pedal)
        return plan[len(notes)-1].travel

    three = [(0., 60), (.16, 60), (.32, 60)]
    assert .78 < run(three) < .82
    assert run(three[:2]) == run(three, vel=.5) == run(three, duration=.16) == 1.
    assert run(three, pedal=((.2, 1.),)) == 1.
    assert run(three) < run(three, pedal=((.2, .5),)) < 1.
    assert run([*three[:2], (.24, 62), three[-1]]) == 1.
    assert run([*three[:2], (.24, 36), three[-1]]) == run(three)


def test_forte_reset_replay_and_speed_override():
    assert "forte_reset" not in SOURCE.to_spec()
    with pytest.raises(ValueError, match="forte_reset"):
        Piano.grand(forte_reset=1.)
    with pytest.raises(ValueError, match="forte_reset"):
        replace(SOURCE, forte_reset=np.nan)
    model = replace(SOURCE, forte_reset=1.)
    notes = [(t, Note(60, .16, .86)) for t in (.2, .52, .84)]
    a, b = [score(p, notes) for p in (SOURCE, model)]
    out = stem(b)
    assert not np.array_equal(stem(a), out)
    np.testing.assert_array_equal(out, stem(Score.from_json(b.to_json())))
    fixed = [*notes[:2], (.84, notes[-1][1].param(hammer_speed=3.))]
    np.testing.assert_array_equal(stem(score(SOURCE, fixed)), stem(score(model, fixed)))


def test_rapid_touch_audio_override_and_bounds():
    assert "rapid_touch" not in SOURCE.to_spec()
    with pytest.raises(ValueError, match="rapid_touch"):
        Piano.grand(rapid_touch=1.)
    for value in (True, np.nan, -.01, 1.1):
        with pytest.raises(ValueError, match="rapid_touch"):
            replace(SOURCE, rapid_touch=value)
    model = replace(SOURCE, rapid_touch=1.)
    notes = [(0., Note(65, .05, .2)), (.12, Note(65, .05, .2)), (.24, Note(65, .05, .2))]
    ref, updated = (score(p, notes) for p in (SOURCE, model))
    assert ref.events == updated.events
    a, b = stem(ref), stem(updated)
    np.testing.assert_array_equal(a[:, :3520], b[:, :3520])
    assert np.linalg.norm(a[:, 3520:4200]) > np.linalg.norm(b[:, 3520:4200])
    np.testing.assert_array_equal(b, stem(Score.from_json(updated.to_json())))
    fixed = [*notes[:2], (.24, Note(65, .05, .2).param(hammer_speed=.9))]
    np.testing.assert_array_equal(stem(score(SOURCE, fixed)), stem(score(model, fixed)))


def test_escapement_depends_on_key_history_and_pedal_at_release():
    events = [SimpleNamespace(time=t, end=t+.05, pitch=62, vel=.16) for t in np.arange(15)*.1]

    def series(notes, depth=0., amount=1.):
        pedal = ((events[1].end, depth), (.19, 0.))
        plan = strikes(notes, CLOCK, RATE, 0., rapid_touch=1., escapement=amount, sustain_pedal=pedal)
        return np.array([s.travel for s in plan.values()])

    base = series(events, amount=0.)
    dry = series(events)
    np.testing.assert_array_equal(dry[:6], series(events[:6]))
    assert dry[2] < base[2] and dry.min() > 0. and dry[-1] > dry[2]
    assert series(events, 1.)[2] == base[2]
    assert series(events, .5)[2] == pytest.approx((base[2]+dry[2])/2)
    np.testing.assert_array_equal(series(events, 1.)[3:], dry[3:])
    trill = [SimpleNamespace(**{**vars(e), "pitch": 62+i%2, "time": e.time/2, "end": e.time/2+.03})
             for i, e in enumerate(events)]
    np.testing.assert_array_equal(series(trill), series(trill, amount=0.))


def test_escapement_render_and_explicit_speed():
    assert "escapement" not in SOURCE.to_spec()
    with pytest.raises(ValueError, match="escapement"):
        replace(SOURCE, escapement=1.)
    base = replace(SOURCE, rapid_touch=1.)
    for bad in (-.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="escapement"):
            replace(base, escapement=bad)
    model = replace(base, escapement=1.)
    notes = [(0., Note(65, .05, .2)), (.1, Note(65, .05, .2)), (.2, Note(65, .05, .2))]
    changed = score(model, notes)
    a, b = stem(score(base, notes)), stem(changed)
    assert np.linalg.norm(b[:, 3200:4000]) < np.linalg.norm(a[:, 3200:4000])
    np.testing.assert_array_equal(b, stem(Score.from_json(changed.to_json())))
    fixed = [*notes[:2], (.2, Note(65, .05, .2).param(hammer_speed=.9))]
    for seq, pedal in [(fixed, ()), (notes, ((0, 1.), (.4, 0.)))]:
        np.testing.assert_array_equal(stem(score(base, seq, pedal)), stem(score(model, seq, pedal)))


def test_hammer_reset_changes_only_quiet_same_key_returns():
    model = replace(LIVE, hammer_reset=1.)
    assert "hammer_reset" not in LIVE.to_spec()
    assert build_instrument(model.to_spec()) == model
    pair = [(0, Note(62, .14, .25)), (.18, Note(62, .13, .22))]
    s = score(model, pair)
    a, b = stem(score(LIVE, pair)), stem(s)
    np.testing.assert_array_equal(a[:, :2880], b[:, :2880])
    assert 0 < np.linalg.norm(b[:, 3000:4300]) < np.linalg.norm(a[:, 3000:4300])
    np.testing.assert_array_equal(b, stem(Score.from_json(s.to_json())))
    for next_hit in [(.18, Note(63, .13, .22)), (.18, Note(62, .13, .60)),
                     (.7, Note(62, .13, .22)), (.18, Note(62, .13, .22).param(hammer_speed=.9))]:
        events = [pair[0], next_hit]
        np.testing.assert_array_equal(stem(score(LIVE, events)), stem(score(model, events)))


def test_hammer_reset_validation_and_tempo():
    for bad in [True, -1., 1.01, np.nan, np.inf]:
        with pytest.raises(ValueError, match="hammer_reset"):
            replace(LIVE, hammer_reset=bad)
    with pytest.raises(ValueError, match="graded"):
        Piano.grand(hammer_reset=.5)
    notes = [(0, Note(55, .20, .2)), (.32, Note(55, .07, .2))]
    s = score(LIVE, notes)
    plan = strikes(s.events_of("p"), s.tempo_map(), RATE, 0., reset=1.)
    assert plan[0].travel == 1.
    assert .24 < plan[1].travel < 1.
    for pitch, gate, at in [(55, .4, .4), (55, .4, .3), (55, .6, .7), (21, .10, .15), (90, .10, .15)]:
        notes = [(0, Note(pitch, gate, .2)), (at, Note(pitch, .07, .2))]
        s = score(LIVE, notes)
        assert strikes(s.events_of("p"), s.tempo_map(), RATE, 0., reset=1.)[1].travel == 1.


def test_note_and_track_controls_preserve_midi_and_solo():
    notes = [(0, Note(69, 0.13, 0.69)), (0.25, Note(69, 0.16, 0.64))]
    ref = score(SOURCE, notes)
    live = score(LIVE, notes)
    assert "restrike" not in SOURCE.to_spec() and "repetition_damping" not in SOURCE.to_spec()
    assert build_instrument(LIVE.to_spec()) == LIVE
    assert ref.events == live.events
    a, b = stem(ref), stem(live)
    # First key release, first hammer influence and tempo change are distinct.
    np.testing.assert_array_equal(a[:, :2080], b[:, :2080])
    assert np.std(a[:, 2350:3420]) > np.std(b[:, 2350:3420])
    np.testing.assert_array_equal(b, stem(Score.from_json(live.to_json())))
    for events in [notes[:1], [notes[0], (0.25, Note(70, 0.16, 0.64))], [notes[0], (2, notes[1][1])]]:
        np.testing.assert_array_equal(stem(score(SOURCE, events)), stem(score(LIVE, events)))


def test_under_pedal_impact_alone_changes_second_attack():
    notes = [(0, Note(55, 0.15, 0.87)), (0.3, Note(55, 0.2, 0.65))]
    marks = [(0, 1.0), (0.7, 0.0)]
    a = stem(score(SOURCE, notes, marks))
    b = stem(score(LIVE, notes, marks))
    np.testing.assert_array_equal(a, stem(score(replace(LIVE, restrike=0.0), notes, marks)))
    np.testing.assert_array_equal(a[:, :4000], b[:, :4000])
    assert np.std(a[:, 4000:] - b[:, 4000:]) > 1.0e-5
    np.testing.assert_allclose(
        b, stem(score(replace(LIVE, ring_method="direct"), notes, marks)), rtol=1.0e-5, atol=2.0e-8
    )


def test_no_bleed_between_tracks_or_silent_keys():
    s = score(LIVE, [(0, Note(62, 0.12, 0.6)), (0.19, Note(62, 0.09, 0.0)), (0.22, Note(63, 0.11, 0.5))])
    assert not strikes(s.events, s.tempo_map(), RATE, 1.0, 1.0)
    one = stem(s)
    stem(score(LIVE, [(0, Note(62, 0.12, 0.6)), (0.19, Note(62, 0.09, 0.75))]))
    np.testing.assert_array_equal(one, stem(s))


@pytest.mark.parametrize(
    "gap,touch,active", [(0.0, 0.6, False), (0.07, 0.6, True), (0.07, 0.12, False), (0.35, 0.8, False)]
)
def test_preparation_range_and_pedal(gap, touch, active):
    events = [SimpleNamespace(pitch=58, time=t, end=t + 0.2, vel=touch) for t in (0.0, 0.2 + gap)]
    plan = strikes(events, CLOCK, RATE, 0.0, 1.0)
    early = plan[0].preparation
    assert bool(early) == active and 0 <= early <= 1 and not plan[1].preparation
    curves = graded_curves(((0.0, 1.0), (0.12, 0.0)), 58, RATE, 0.5, 0.18, preparation=early)
    normal = graded_curves(((0.0, 1.0), (0.12, 0.0)), 58, RATE, 0.5, 0.18)
    np.testing.assert_array_equal(curves, normal)


def test_propagation_rotates_and_attenuates_each_mode_once():
    # 25 and 50 cycles per second over 10 ms give quarter and half turns.
    times = np.array([0, 10, 20, 50])
    slots = np.zeros((4, 64), complex)
    strike = Strike(0, times, slots, 0.5)
    omega = 2 * np.pi * np.array([25.0, 50.0])
    loss = (15, np.full(25, 0.5), np.full(25, 0.1))
    strike.transfer(omega, np.zeros(2), np.ones(2), np.ones(2), 1000, 40, 0.0, 0.0, 1, loss, None, 8.0)
    np.testing.assert_allclose(slots[1, :2], np.array([1j, -1]) * 10 ** (-0.03), atol=1.0e-14)
    np.testing.assert_allclose(slots[2, :2], np.array([-0.5, 0.1]) * 10 ** (-0.06), atol=1.0e-14)
    assert not np.any(slots[[0, 3]])
    vel, pos = replace(strike, index=1).incident(omega)
    np.testing.assert_allclose(vel, [0.0, -0.5 * 10 ** (-0.03)], atol=1.0e-14)
    np.testing.assert_allclose(pos, [0.5 * 10 ** (-0.03) / omega[0], 0.0], atol=1.0e-14)


@pytest.mark.parametrize(
    "a,b", [(-0.0001, -0.0002), (-0.00002, 0.00004), (0.00023, 0.00018), (0.000087, -0.000012), (0.0001, 0.0001)]
)
def test_felt_work_equals_change_in_elastic_energy(a, b):
    coefficient = 2.1e9
    step = 4.9e-8
    force = _felt_force(a, b, step, coefficient, 2.3)
    end = b - step * force
    energy = coefficient * (max(0.0, end) ** 3.3 - max(0.0, a) ** 3.3) / 3.3
    assert force >= 0 and force * (end - a) == pytest.approx(energy, abs=2.0e-12)


@pytest.mark.parametrize("key", [30, 57, 76, 97])
def test_contact_sweep_cannot_create_extra_energy(key):
    times = np.rint(np.arange(9) * RATE / 12.0).astype(int)
    states = np.zeros((len(times), 64), complex)
    mass, felt = action(key)
    for i in range(len(times)):
        audit = {}
        struck_string(
            440.0 * np.exp2((key - 69) / 12.0),
            RATE,
            RATE,
            [0.85, 0.88, 0.4, 0.25, 0.77, 0.71][i % 6],
            stiffness=SOURCE.string_response(key)[0],
            radiation=True,
            grand_key=key,
            balanced=True,
            ring_method="blocks",
            hammer_mass_scale=mass,
            felt_stiffness_scale=felt,
            _strike=Strike(i, times, states, 1.0),
            _audit=audit,
        )
        if i:
            assert audit["separated"]
            assert audit["combined_energy"] + audit["hammer_energy"] <= 1.0001 * (
                audit["initial_energy"] + audit["incoming_energy"]
            )


def test_a_zero_speed_hammer_cannot_restrike_a_ringing_key():
    ctx = RenderContext(RATE, 60.0)
    a = Strike(0, np.array([0, 1600]), np.full((2, 64), 0.25j), 1.0)
    v = PianoVoice(220.0, 57, 0.1, 0.78, dict(hammer_speed=0.0), (), a)
    state = a.states.copy()
    assert not np.any(LIVE.voice(v, ctx, np.random.default_rng(7)))
    np.testing.assert_array_equal(state, a.states)


@pytest.mark.parametrize("field", ["restrike", "repetition_damping"])
@pytest.mark.parametrize("bad", [True, "1", None, -0.1, 1.1, np.nan, np.inf])
def test_invalid_coefficients(field, bad):
    with pytest.raises(ValueError, match=field):
        replace(SOURCE, **{field: bad})
    with pytest.raises(ValueError, match="graded"):
        Piano.grand(**{field: 0.5})
