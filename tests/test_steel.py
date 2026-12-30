from fractions import Fraction

import numpy as np
import pytest
from notes import Score, Song, SteelGuitar, Track, strum
from notes.ears.steel_dispersion import fit_steel_dispersion, steel_stiffness
from notes.ears.steel_ring import fit_fret_balance, fit_fret_losses
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.steel import STIFFNESS, modes


def test_pick_spread_only_affects_picked_overtones():
    base = SteelGuitar.concert(contact=0.)
    tuned = SteelGuitar.concert(contact=0., pick_spread=55.)
    assert 'pick_spread' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned

    def pluck(model, **params):
        v = Voice(440., 69, .4, .8, dict(string=1, **params))
        return model.voice(v, RenderContext(24000, 100.), np.random.default_rng(42))

    np.testing.assert_array_equal(pluck(base, pick_spread=55.), pluck(tuned))
    np.testing.assert_array_equal(pluck(base, legato=True), pluck(tuned, legato=True))
    for bad in (True, np.nan, 101., -.1):
        with pytest.raises(ValueError, match='pick_spread'):
            pluck(base, pick_spread=bad)
    a, b = [abs(np.fft.rfft(pluck(m)[480:5280]*np.hanning(4800))) for m in (base, tuned)]
    assert np.linalg.norm(b[500:900]) < .75*np.linalg.norm(a[500:900])
    assert np.linalg.norm(b[84:92]) == pytest.approx(np.linalg.norm(a[84:92]), rel=.001)


def test_peak_softening_targets_upper_modes():
    base = SteelGuitar.concert()
    assert 'peak_softening' not in base.to_spec()
    tuned = SteelGuitar.concert(peak_softening=1.)
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (-1., True, np.nan, 1.5):
        with pytest.raises(ValueError):
            SteelGuitar.concert(peak_softening=bad)

    def pluck(g, pitch, wire):
        v = Voice(440*2**((pitch-69)/12), pitch, .32, .85, dict(string=wire))
        return g.voice(v, RenderContext(24000, 100.), np.random.default_rng(42))

    np.testing.assert_array_equal(pluck(base, 45, 5), pluck(tuned, 45, 5))
    a, b = [abs(np.fft.rfft(pluck(g, 76, 1)[480:5280]*np.hanning(4800))) for g in (base, tuned)]
    assert np.linalg.norm(b[400:1100]) < np.linalg.norm(a[400:1100])
    assert np.linalg.norm(b[120:145]) == pytest.approx(np.linalg.norm(a[120:145]), rel=.001)


def test_fret_balance():
    t = np.arange(6000)/24000
    low, high = (np.sin(2*np.pi*f*t) for f in (440., 880.))
    data = [(1, 5, low+.5*high, low+.12*high)]
    table = fit_fret_balance(data, 24000)
    assert table[0][3]-table[0][2] == pytest.approx(9.3, abs=.2)
    for bad in ([], [(1, 5, low*0, low)], [(1, 5, low, high[:150])], [(7, 5, low, high)]):
        with pytest.raises(ValueError):
            fit_fret_balance(bad, 24000)
    base = SteelGuitar.concert()
    tuned = SteelGuitar.concert(fret_balance=table)
    assert 'fret_balance' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (table*2, [(1, 5, *([13.]*10))], [(1, 5, np.nan)], [(0, 3, *([1.]*10))]):
        with pytest.raises(ValueError):
            SteelGuitar.concert(fret_balance=bad)

    def pluck(g, wire):
        v = Voice(440., 69, .3, .65, dict(string=wire))
        return g.voice(v, RenderContext(24000, 100.), np.random.default_rng(42))

    np.testing.assert_array_equal(pluck(base, 2), pluck(tuned, 2))
    def ratio(g):
        power = abs(np.fft.rfft(pluck(g, 1)[:6000]*np.hanning(6000)))
        return power[220]/power[110]

    assert ratio(tuned) > 2*ratio(base)


def test_fret_losses_from_paired_decay():
    t = np.arange(36000)/24000
    wave = np.sin(2*np.pi*440*t)
    ref = wave*10**(-9*t/20.)
    syn = wave*10**(-3*t/20.)
    table = fit_fret_losses([(1, 5, ref, syn)], 24000)
    assert table[0][:2] == (1, 5)
    assert table[0][2] == pytest.approx(5., abs=.12)
    assert not any(table[0][3:])
    for bad in ([], [(1, 5, ref[:20], syn)], [(1, 5, wave*0, syn)], [(7, 5, ref, syn)]):
        with pytest.raises(ValueError):
            fit_fret_losses(bad, 24000)
    base = SteelGuitar.concert()
    assert "fret_losses" not in base.to_spec()
    tuned = build_instrument(SteelGuitar.concert(fret_losses=table).to_spec())
    for key in (69, 70):
        voice = Voice(440*2**((key-69)/12), key, 1.6, .7, dict(string=1))
        a, b = [m.voice(voice, RenderContext(24000, 90), np.random.default_rng(411)) for m in (base, tuned)]
        np.testing.assert_array_equal(a[:3360], b[:3360])
        assert np.array_equal(a, b) == (key == 70)
    for invalid in (table*2, [(7, 0, *([0.]*10))], [(1, 5, *([np.nan]*10))], [(1, 5)]):
        with pytest.raises(ValueError, match="fret_losses"):
            SteelGuitar.concert(fret_losses=invalid)


def test_steel_stiffness_from_detuned_upper_modes_without_fundamental():
    sr = 24000
    t = np.arange(sr)/sr
    notes = []
    for fret in (0, 4, 9):
        hz = 440.*2**((59+fret-69+.13)/12)
        b = 51.e-6*2**(fret/6.)
        y = sum(np.cos(2*np.pi*t*hz*h*np.sqrt(1.+b*h*h))/h for h in range(2, 11))
        notes.append((2, fret, y))
        assert steel_stiffness(y, sr, 2, fret) == pytest.approx(51.e-6, abs=.2e-6)
    fit = fit_steel_dispersion([*notes, notes[0], (2, 10, np.zeros(sr))], sr)
    assert fit.rejected == 1 and fit.frets_used == (0, 3, 0, 0, 0, 0)
    assert fit.open_stiffness[1] == pytest.approx(51.e-6, abs=.2e-6)
    assert fit.open_stiffness[0] == STIFFNESS[0]
    assert fit_steel_dispersion(notes[:2], sr).open_stiffness == tuple(STIFFNESS)


def test_custom_stiffness_changes_only_selected_wire_and_keeps_fundamental():
    values = list(STIFFNESS)
    values[1] *= 1.3
    base = SteelGuitar.concert()
    model = SteelGuitar.concert(open_stiffness=values)
    assert 'open_stiffness' not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    for bad in ([1.], [np.nan]*6, [True]*6, [.01]*6):
        with pytest.raises(ValueError, match='open_stiffness'):
            SteelGuitar(open_stiffness=bad)
    np.testing.assert_array_equal(play(65, inst=base, string=1), play(65, inst=model, string=1))
    assert not np.array_equal(play(65, inst=base, string=2), play(65, inst=model, string=2))
    hz = modes(1, 10, 440., .65, 24000, open_stiffness=model.open_stiffness)[1]
    assert hz[0] == 440. and hz[1] > 880.


def play(pitch=52, vel=.65, sr=24000, inst=None, **params):
    inst = inst or SteelGuitar()
    v = Voice(440*2**((pitch-69)/12), pitch, .4, vel, params)
    return inst.voice(v, RenderContext(sr, 96), np.random.default_rng(42))


@pytest.mark.parametrize('sr', (8000, 22050, 44100, 48000, 96000))
def test_positions_and_moving_pitch(sr):
    for string, base in enumerate((64, 59, 55, 50, 45, 40), 1):
        for fret in (0, 20):
            y = play(base+fret, sr=sr, string=string, slide=-1, vibrato=.2)
            assert len(y) == round(.4*sr)+round(.09*sr)
            assert np.isfinite(y).all() and np.std(y) > .0001
            assert np.max(abs(y[-4:])) < .01
    assert not np.any(play(vel=0., sr=sr))


def test_string_geometry_and_modes():
    np.testing.assert_array_equal(play(), play(string=4))
    assert not np.array_equal(play(), play(string=5))
    for k in range(6):
        h, f, _, rate, _ = modes(k, 12, 220., .9, 24000)
        assert f[0] == 220
        assert np.isclose(f[1], 440*np.sqrt((1+16*STIFFNESS[k])/(1+4*STIFFNESS[k])))
        assert np.all(rate > 0) and np.all(f < 12000) and len(f) == len(h)


def test_timbre_and_dynamics():
    def colour(x):
        power = abs(np.fft.rfft(x[:2400]*np.hanning(2400)))**2
        return power[150:].sum()/power.sum()
    soft = play(vel=.35)
    medium = play(vel=.63)
    hard = play(vel=.9)
    assert np.std(hard) > np.std(medium) > np.std(soft)
    assert colour(hard) > 2*colour(soft)
    assert colour(play(pick_hardness=.95)) > colour(play(pick_hardness=.1))
    assert not np.array_equal(play(pick_position=.21), play(pick_position=.3))
    assert np.std(play(legato=True)) < np.std(play())
    assert np.std(play(inst=SteelGuitar(sustain=.3))[-3000:]) < np.std(play()[-3000:])
    for vel in (.35, .63, .9):
        np.testing.assert_allclose(play(vel=vel+1e-8), play(vel=vel-1e-8), atol=1e-5)


def test_contact_and_curves():
    no_contact = SteelGuitar(contact=0.)
    assert np.std(play()[:2400]-play(inst=no_contact)[:2400]) > .001
    np.testing.assert_array_equal(play(legato=True), play(inst=no_contact, legato=True))
    np.testing.assert_array_equal(play()[9600:], play(inst=no_contact)[9600:])
    np.testing.assert_allclose(play(), play(pitch_points=((0., 0.),)), atol=1.e-6)
    assert not np.array_equal(play(), play(bend=2.))
    assert SteelGuitar().choke_group_for(56, {'string': 2}) == 'string-2'
    assert SteelGuitar().choke_group_for(56, {}) is None
    assert SteelGuitar(damp_replucks=False).choke_group_for(56, {'string': 2}) is None


@pytest.mark.parametrize('key,value', [('sustain', 0), ('contact', -1), ('release', False), ('level', np.nan),
                                       ('pick_position', .6), ('pick_hardness', np.inf), ('damp_replucks', 1)])
def test_bad_settings(key, value):
    with pytest.raises(ValueError):
        SteelGuitar(**{key: value})


@pytest.mark.parametrize('params', [dict(string=True), dict(string=7), dict(string=2.5), dict(string=None),
                                    dict(pick_hardness=1.1), dict(pick_position=0)])
def test_bad_note(params):
    with pytest.raises(ValueError):
        play(**params)


def test_strum_direction_gaps_and_json():
    shape = (None, 3, 2, None, 1, 0)
    inst = SteelGuitar(pick_hardness=.43)
    assert build_instrument(inst.to_spec()) == inst
    for direction, pitches, strings in [('down', [48, 52, 60, 64], [5, 4, 2, 1]),
                                        ('up', [64, 60, 52, 48], [1, 2, 4, 5])]:
        music = strum(shape, dur=2, spread=Fraction(1, 8), direction=direction, vel=.7)
        score = Song(Track('g', inst)(music), sample_rate=24000, bpm=120, seed=441).compile()
        events = sorted(score.events, key=lambda e: e.time)
        assert [e.pitch for e in events] == pitches
        assert [dict(e.params)['string'] for e in events] == strings
        assert [e.time*32 for e in events] == [0, 1, 3, 4]
        assert all(e.end == 2 and e.vel == .7 for e in events)
        np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    assert strum((None, None, None, 0, None, None)).dur == 1


@pytest.mark.parametrize('shape', [(None,)*6, (0,)*5, (False,)*6, (-1,)*6, (25,)*6])
def test_bad_strum(shape):
    with pytest.raises(ValueError):
        strum(shape)


@pytest.mark.parametrize('kwargs', [dict(direction='left'), dict(spread=-1), dict(spread=1)])
def test_bad_stroke(kwargs):
    with pytest.raises(ValueError):
        strum((0,)*6, **kwargs)
