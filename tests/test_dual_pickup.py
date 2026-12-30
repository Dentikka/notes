from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Score, SingleCoilGuitar, Song, Track, place
from notes.ears.pick_envelopes import fit_electric_losses, fit_pick_envelopes, fit_pick_treble, fit_pickup_balance
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.coil import OPEN
from notes.engine.dual_pickup import modes


def test_partial_beats_preserve_pitch_and_wound_strings():
    base = SingleCoilGuitar.dual_pick()
    tuned = replace(base, partial_beats=1.)
    assert 'partial_beats' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for opts in [dict(polarization=0.), dict(bridge_only=True), dict(neck_only=True),
                 dict(partial_beats=np.nan), dict(partial_beats=1.1)]:
        with pytest.raises(ValueError, match='partial_beats'):
            replace(tuned, **opts)
    for wire, key in [(2, 69), (4, 55), (2, 60)]:
        freq = 440.*np.exp2((key-69)/12.)
        v = Voice(freq, key, 1., .7, dict(string=wire))
        x, y = [m.voice(v, RenderContext(24000, 90), np.random.default_rng(42)) for m in (base, tuned)]
        if wire == 4 or key == 60:
            np.testing.assert_array_equal(x, y)
        else:
            diff = (x-y)[4800:21600]
            peak = np.argmax(abs(np.fft.rfft(diff*np.hanning(len(diff)), 24000)))
            assert min(abs(peak-freq*k) for k in (3, 4)) < 25


def test_pickup_balance_relative_levels_and_string_scope():
    sr = 24000
    pairs = []
    for fret in (1, 4, 7):
        t = np.arange(sr)*2*np.pi*440*2**((OPEN[1]+fret-69)/12)/sr
        x, y = np.sin(t), np.sin(2*t)
        pairs.append((2, fret, x+.2*y, .3*(x+.1*y)))
    table = fit_pickup_balance(pairs, sr)
    assert table[1][1]-table[1][0] == pytest.approx(.85*20*np.log10(2), abs=.05)
    assert fit_pickup_balance(pairs+pairs[:1]*4, sr) == table
    for bad in ([], pairs[:1]*3, [(7, 0, x, x)]):
        with pytest.raises(ValueError):
            fit_pickup_balance(bad, sr)
    base = SingleCoilGuitar.dual_pick(bridge_only=True)
    assert "pickup_balance" not in base.to_spec()
    tuned = build_instrument(replace(base, pickup_balance=table).to_spec())
    for wire in (1, 2):
        voice = Voice(440., 69, .5, .75, dict(string=wire))
        a, b = [m.voice(voice, RenderContext(sr, 90), np.random.default_rng(42)) for m in (base, tuned)]
        assert np.array_equal(a, b) == (wire == 1)
    for bad in (table[:2], [(1.,)*9]*6, [(np.nan,)*10]*6, [(11.,)*10]*6):
        with pytest.raises(ValueError, match="pickup_balance"):
            replace(base, pickup_balance=bad)


def test_plain_upper_balance():
    from notes.engine.dual_pickup import upper_balance

    gain = np.linspace(-1., 1., 56)
    gain[3] = 0.
    adjusted = upper_balance(gain, 0, 81, .45, 1.)
    assert np.linalg.norm(adjusted) == pytest.approx(np.linalg.norm(gain))
    assert adjusted[3] == 0.
    assert adjusted[2]/adjusted[0] > gain[2]/gain[0]
    np.testing.assert_array_equal(upper_balance(gain, 0, 81, 1., 1.), gain)
    base = SingleCoilGuitar.dual_pick(amplified=False)
    tuned = replace(base, upper_balance=1.)
    assert 'upper_balance' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, np.nan, 1.1, -.1):
        with pytest.raises(ValueError, match='upper_balance'):
            replace(base, upper_balance=bad)
    for opts in (dict(bridge_only=True), dict(neck_only=True)):
        with pytest.raises(ValueError, match='upper_balance'):
            replace(tuned, **opts)
    for key, wire, same in [(64, 1, True), (71, 3, True), (72, 2, False), (81, 1, False)]:
        v = Voice(440*2**((key-69)/12), key, .24, .8, dict(string=wire, pick_hardness=.45))
        a, b = [m.voice(v, RenderContext(24000, 100.), np.random.default_rng(42)) for m in (base, tuned)]
        assert np.isfinite(b).all() and np.array_equal(a, b) == same


def test_sustained_electric_fret_loss_and_position_isolation():
    sr = 24000
    t = np.arange(round(2.2*sr))/sr
    tone = np.sin(2*np.pi*440*t)
    ref = tone*10**(-9*t/20.)
    syn = tone*10**(-3*t/20.)
    table = fit_electric_losses([(1, 5, ref, syn)], sr)
    assert table[0][:2] == (1, 5)
    assert table[0][2] == pytest.approx(5.7, abs=.05)
    assert not any(table[0][3:])
    for bad in ([], [(1, 5, ref[:20], syn)], [(1, 5, ref*0, syn)], [(0, 5, ref, syn)]):
        with pytest.raises(ValueError):
            fit_electric_losses(bad, sr)
    base = SingleCoilGuitar.dual_pick(length_loss=1., amplified=False)
    assert "fret_losses" not in base.to_spec()
    tuned = build_instrument(replace(base, fret_losses=table).to_spec())
    with pytest.raises(ValueError, match="fret_losses"):
        replace(tuned, length_loss=0.)
    for bad in (table*2, [(7, 0, *([0.]*6))], [(1, 5, *([np.nan]*6))], [(1, 5)]):
        with pytest.raises(ValueError, match="fret_losses"):
            replace(base, fret_losses=bad)
    for wire in (1, 2):
        v = Voice(440., 69, 1.5, .75, dict(string=wire))
        a, b = [m.voice(v, RenderContext(sr, 90), np.random.default_rng(411)) for m in (base, tuned)]
        np.testing.assert_array_equal(a[:4800], b[:4800])
        assert np.array_equal(a, b) == (wire == 2)


def test_pick_treble_respects_frets_and_shape():
    sr = 24000
    phase = np.arange(sr//2)*2*np.pi/sr
    ref = np.sin(220*phase) + .05*np.sin(3300*phase)
    syn = np.sin(220*phase) + .2*np.sin(3300*phase)
    pairs = [(5, fret, ref, syn) for fret in (1, 3, 5)]
    table = fit_pick_treble(pairs, sr)
    assert table[4] == pytest.approx((-10.1,)*4, abs=.1)
    assert all(not row for i, row in enumerate(table) if i != 4)
    for bad in ([], pairs[:1]*4, [(1, 0, ref[:20], syn)], [(1, 0, ref, syn*0)]):
        with pytest.raises(ValueError):
            fit_pick_treble(bad, sr)
    g = SingleCoilGuitar.dual_pick(bridge_only=True)
    assert "pick_treble" not in g.to_spec()
    tuned = replace(g, pick_treble=table)
    assert build_instrument(tuned.to_spec()).pick_treble == table
    for bad in (table[:5], [(0.,)*3]*6, [(np.nan,)*4]*6, [(7.,)*4]*6):
        with pytest.raises(ValueError, match="pick_treble"):
            replace(g, pick_treble=bad)
    for string in (4, 5):
        pitch = OPEN[string-1]+3
        v = Voice(440*2**((pitch-69)/12), pitch, 1., .7, dict(string=string))
        a, b = [m.voice(v, RenderContext(sr, 90), np.random.default_rng(411)) for m in (g, tuned)]
        assert np.array_equal(a, b) == (string == 4)
        np.testing.assert_array_equal(a[sr:], b[sr:])


def test_warm_bridge_changes_sustained_high_e_and_b_only():
    base = SingleCoilGuitar.dual_pick(bridge_only=True, bridge_attack=1., amplified=False)
    assert "bridge_profile" not in base.to_spec()
    with pytest.raises(ValueError, match="bridge_profile"):
        replace(base, bridge_profile="unknown")
    with pytest.raises(ValueError, match="bridge_profile"):
        SingleCoilGuitar.dual_pick(bridge_profile="warm")
    warm = replace(base, bridge_profile="warm")
    assert build_instrument(warm.to_spec()) == warm
    for wire, pitch in enumerate(OPEN, 1):
        hz = 440.*2**((pitch+5-69)/12)
        v = Voice(hz, pitch+5, .55, .75, dict(string=wire))
        a, b = [m.voice(v, RenderContext(24000, 90), np.random.default_rng(411)) for m in (base, warm)]
        if wire >= 3:
            np.testing.assert_array_equal(a, b)
            continue
        f = np.fft.rfftfreq(2400, 1/24000)
        powers = abs(np.fft.rfft(np.stack([a, b])[:, 6000:8400]*np.hanning(2400)))**2
        upper = powers[:, f>4.5*hz].sum(1)/powers.sum(1)
        assert upper[1] < upper[0]


def test_bridge_attack_tracks_harmonic_frequency_at_high_frets():
    from notes.engine.dual_pickup import high_e_attack

    low, high = (high_e_attack(1., hz) for hz in (440., 784.))
    assert low[0][4] > 1. > high[0][4]
    assert high[0][5] == low[0][5] == high[0][4]
    assert low[-1] == high[-1] == (.6, *([1.]*10))


def test_bridge_attack_is_a_composable_high_e_preset():
    factory = SingleCoilGuitar.dual_pick
    with pytest.raises(ValueError, match="bridge_attack"):
        factory(bridge_attack=1.)
    for bad in (1.1, -.1, np.nan):
        with pytest.raises(ValueError, match="bridge_attack"):
            factory(bridge_only=True, bridge_attack=bad)
    tables = [(), ((.05, 1., .7),)] + [()]*4
    plain = factory(bridge_only=True, pick_envelopes=tables)
    active = factory(bridge_only=True, pick_envelopes=tables, bridge_attack=1.)
    assert build_instrument(active.to_spec()) == active
    assert active.pick_envelopes[1:] == plain.pick_envelopes[1:]
    with pytest.raises(ValueError, match="conflicts"):
        factory(bridge_only=True, pick_envelopes=[tables[1], *tables[1:]], bridge_attack=.4)
    ctx = RenderContext(24000, 90)
    def play(g, **params):
        voice = Voice(440., 69, .85, .75, params)
        return g.voice(voice, ctx, np.random.default_rng(814))
    for opts in (dict(string=2), dict(string=1, legato=True), dict(string=1, palm_mute=True)):
        np.testing.assert_array_equal(play(plain, **opts), play(active, **opts))
    a, b = play(plain, string=1), play(active, string=1)
    def energy(x):
        p = abs(np.fft.rfft(x[360:2040]*np.hanning(1680)))**2
        f = np.fft.rfftfreq(1680, 1./ctx.sr)
        return p[(f>=2400)&(f<=5000)].sum()/p.sum()
    assert energy(b) < energy(a)
    np.testing.assert_allclose(a[16000:], b[16000:], atol=1e-8)


def test_pick_envelopes_follow_string_and_leave_legato_and_sustain_alone():
    source = SingleCoilGuitar.dual_pick(amplified=False)
    assert "pick_envelopes" not in source.to_spec()
    tables = [(), ((.05, 1., .2), (.3, 1., 1.)), (), (), (), ()]
    fitted = replace(source, pick_envelopes=tables)
    assert build_instrument(fitted.to_spec()) == fitted
    def play(g, wire=2, **params):
        v = Voice(329.63, 64, .5, .75, dict(string=wire, **params))
        return g.voice(v, RenderContext(24000, 90), np.random.default_rng(42))
    for opts in (dict(wire=1), dict(legato=True), dict(palm_mute=True)):
        np.testing.assert_array_equal(play(source, **opts), play(fitted, **opts))
    a, b = play(source), play(fitted)
    assert np.linalg.norm(a-b) > 1e-4
    np.testing.assert_allclose(a[9600:], b[9600:], atol=1e-8)
    for bad in [tables[:5], [((0., -1.),)]*6, [((.2, 1.), (.1, 2.))]*6]:
        with pytest.raises(ValueError, match="pick_envelopes"):
            replace(source, pick_envelopes=bad)


def test_pick_level_fit_requires_distinct_frets_and_ignores_overall_gain():
    t = np.arange(9600)/24000
    a = []
    for fret in (0, 3, 5):
        phase = 2*np.pi*440*2**((64+fret-69)/12)*t
        x = np.sin(phase)
        y = np.sin(phase*2)
        a.append((1, fret, x+.2*y, .2*(x+.6*y)))
    fit = fit_pick_envelopes(a, 24000)
    assert .5 < fit[0][0][2] < .8 and fit[0][-1][2] == 1.
    assert all(not table for table in fit[1:])
    assert fit == fit_pick_envelopes([*a, a[0]], 24000)
    with pytest.raises(ValueError, match="distinct"):
        fit_pick_envelopes([a[0]]*3, 24000)
    with pytest.raises(ValueError, match="silent"):
        fit_pick_envelopes([(1, 0, x, x*0)], 24000)


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000, 96000])
def test_dual_pickup_voice(rate):
    g = SingleCoilGuitar.dual_pick(amplified=False)
    ctx = RenderContext(rate, 100.0)
    assert build_instrument(g.to_spec()) == g
    for wire, k in enumerate(OPEN, 1):
        p = k + 9
        v = Voice(440.0 * 2 ** ((p - 69) / 12), p, 0.17, 0.75, dict(string=wire))

        def play(v=v):
            return g.voice(v, ctx, np.random.default_rng(42))

        y = play()
        assert np.isfinite(y).all() and np.any(y)
        np.testing.assert_array_equal(y, play())
        changed = replace(v, params=dict(string=wire, pick_position=0.09))
        assert not np.array_equal(y, play(changed))
        shifted = replace(g, pickup_position=.09)
        assert not np.array_equal(y, shifted.voice(v, ctx, np.random.default_rng(42)))


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_bridge_switch_and_legato(rate):
    base = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True, fret_response=1.)
    bridge = replace(base, bridge_only=True)
    assert "bridge_only" not in base.to_spec()
    assert build_instrument(bridge.to_spec()) == bridge
    with pytest.raises(ValueError, match="bridge_only"):
        replace(bridge, neck_only=True)
    for bad in (1, 0., None, "bridge"):
        with pytest.raises(ValueError, match="bridge_only"):
            replace(base, bridge_only=bad)
    with pytest.raises(ValueError, match="bridge_only"):
        SingleCoilGuitar.flex_pick(bridge_only=True)
    line = place([(0, Note(45, .2, .8).param(string=5)),
                  (.2, Note(48, .25, .75).param(string=5, legato=True))])
    a, b = [Song(Track("lead", g)(line), bpm=60., sample_rate=rate, seed=851, loudness=None).compile()
            for g in (base, bridge)]
    assert a.events == b.events
    x, y = [render_score(s).audio for s in (a, b)]
    assert np.isfinite(y).all()
    for t in (0., .2):
        j = round(t*rate)
        assert not np.allclose(x[:, j:j+1000], y[:, j:j+1000])
    np.testing.assert_array_equal(y, render_score(Score.from_json(b.to_json())).audio)


def test_bridge_keeps_low_modes_and_limits_high_attack():
    from notes.engine.dual_pickup import bridge_response

    h = np.arange(1., 57.)
    for wire in (3, 4, 5):
        settled, transient = bridge_response(wire, h, h*110.)
        assert settled[0] == transient[0] == 0.
        assert np.all(settled[h*110. > 2200] < -10.)
        assert 0. < max(transient) <= 11.
        for fret in (0, 7, 17, 22):
            ratio = 2 ** (fret/12)
            gain, *rest = modes(wire, h, ratio, 110.*ratio, None, None, 0., bridge_only=True)
            assert np.linalg.norm(gain) == pytest.approx(.48)


def test_neck_only_switch_and_bounds():
    base = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True, fret_response=1.)
    assert "neck_only" not in base.to_spec()
    model = replace(base, neck_only=True)
    assert build_instrument(model.to_spec()) == model
    with pytest.raises(ValueError, match="neck_only"):
        SingleCoilGuitar.flex_pick(neck_only=True)
    for bad in (1, 0., None, "neck"):
        with pytest.raises(ValueError, match="neck_only"):
            replace(base, neck_only=bad)
    part = place([(0, Note(59, .25, .75).param(string=3)),
                  (.25, Note(57, .33, .71).param(string=3, legato=True))])
    a, b = [Song(Track("lead", g)(part), bpm=60, sample_rate=24000, seed=51, loudness=None).compile()
            for g in (base, model)]
    assert a.events == b.events
    x, y = [render_score(s).audio for s in (a, b)]
    # The mixer trims each release independently. Compare the two gates.
    assert np.isfinite(y).all() and min(x.shape[1], y.shape[1]) >= 12000
    for section in (slice(0, 6000), slice(6000, 12000)):
        assert np.std(x[:, section]-y[:, section]) > .01*np.std(y[:, section])
    np.testing.assert_array_equal(y, render_score(Score.from_json(b.to_json())).audio)


def test_neck_profiles_require_active_neck_and_roundtrip():
    base = SingleCoilGuitar.dual_pick(neck_only=True, linked_stops=True, fret_response=1., amplified=False)
    assert "neck_profile" not in base.to_spec()
    for bad in (False, None, "parallel", ["single"]):
        with pytest.raises(ValueError, match="neck_profile"):
            replace(base, neck_profile=bad)
    part = place([(0, Note(62, .2, .75).param(string=3)),
                  (.2, Note(59, .25, .68).param(string=3, legato=True))])
    results = []
    for name in ("standard", "single", "humbucker"):
        model = replace(base, neck_profile=name)
        if name != "standard":
            with pytest.raises(ValueError, match="neck_only"):
                replace(model, neck_only=False)
        s = Song(Track("lead", model)(part), bpm=60, sample_rate=24000, seed=52, loudness=None).compile()
        y = render_score(s).audio
        assert np.isfinite(y).all()
        np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)
        for earlier in results:
            assert not np.allclose(earlier[:, :4800], y[:, :4800])
            assert not np.allclose(earlier[:, 4800:9400], y[:, 4800:9400])
        results.append(y)


@pytest.mark.parametrize("profile", ["standard", "single", "humbucker"])
def test_neck_site_changes_readout_but_not_losses(profile):
    h = np.arange(1., 57.)
    for i, key in enumerate(OPEN):
        for fret in (0, 9, 17, 22):
            ratio = 2 ** (fret/12)
            args = (i, h, ratio, 440 * 2 ** ((key+fret-69)/12))
            mixed = modes(*args, None, None, 0.)
            neck = modes(*args, None, None, 0., neck_only=True, neck_profile=profile)
            shifted = modes(*args, .18, None, 0., neck_only=True, neck_profile=profile)
            edge = modes(*args, None, .08, 0., neck_only=True, neck_profile=profile)
            assert not np.allclose(edge[0], neck[0])
            assert np.linalg.norm(neck[0]) == pytest.approx(.48)
            assert not np.allclose(mixed[0], neck[0])
            assert not np.allclose(shifted[0], neck[0])
            for old, new in zip(mixed[1:], neck[1:], strict=True):
                np.testing.assert_array_equal(old, new)


def test_pick_softness_is_limited_to_picked_dual_notes():
    base = SingleCoilGuitar.dual_pick(amplified=False)
    assert "pick_softness" not in base.to_spec()
    soft = replace(base, pick_softness=1.0)
    assert build_instrument(soft.to_spec()) == soft
    with pytest.raises(ValueError, match="pick_softness"):
        SingleCoilGuitar.flex_pick(pick_softness=1.0)
    for bad in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="pick_softness"):
            replace(base, pick_softness=bad)

    ctx = RenderContext(24000, 100.0)

    def play(guitar, legato=False):
        voice = Voice(440.0, 69, 0.6, 0.75, dict(string=1, legato=legato))
        return guitar.voice(voice, ctx, np.random.default_rng(42))

    np.testing.assert_array_equal(play(base, True), play(soft, True))
    a, b = play(base), play(soft)
    assert a.shape == b.shape and np.isfinite(b).all()

    def treble(x, offset):
        power = abs(np.fft.rfft(x[offset:offset+1200] * np.hanning(1200))) ** 2
        return power[150:240].sum() / power.sum()

    assert treble(b, 0) < treble(a, 0)
    assert treble(b, 9600) > treble(a, 9600)


def test_settled_loss_is_smooth_and_positive():
    from notes.engine.dual_pickup import loss_clock, settled_loss

    times = np.arange(6001) / 1000
    clock = loss_clock(times)
    assert not clock[:301].any()
    assert 0 < clock[301] < 1.e-6
    assert np.all((np.diff(clock) >= 0.) & (np.diff(clock) < .001))
    for wire in range(6):
        losses = np.array([settled_loss(wire, np.arange(1., 57.), r) for r in [1., 2., 4.]])
        assert np.all(losses > 0) and np.all(np.diff(losses, axis=0) > 0)
        assert np.all(np.diff(losses, axis=1) > 0)


def test_length_loss_keeps_attack_and_reverses_direction_with_fret():
    base = SingleCoilGuitar.dual_pick(amplified=False)
    assert "length_loss" not in base.to_spec()
    model = replace(base, length_loss=1.)
    assert build_instrument(model.to_spec()) == model
    for value in (True, np.nan, -1., 1.01):
        with pytest.raises(ValueError, match="length_loss"):
            replace(base, length_loss=value)
    with pytest.raises(ValueError, match="length_loss"):
        SingleCoilGuitar.flex_pick(length_loss=1.)
    ctx = RenderContext(16000, 110.)
    for key in (59, 80):
        voice = Voice(440. * 2 ** ((key - 69) / 12), key, 2., .75, dict(string=2))
        a, b = [g.voice(voice, ctx, np.random.default_rng(42)) for g in (base, model)]
        np.testing.assert_array_equal(a[:4801], b[:4801])
        assert np.all(np.isfinite(b)) and a.shape == b.shape
        assert (np.linalg.norm(b[24000:32000]) > np.linalg.norm(a[24000:32000])) == (key == 59)


def test_wire_dispersion_respects_explicit_stiffness():
    base = SingleCoilGuitar.dual_pick(amplified=False)
    model = replace(base, wire_dispersion=1.)
    assert "wire_dispersion" not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    with pytest.raises(ValueError, match="wire_dispersion"):
        replace(base, wire_dispersion=np.inf)
    with pytest.raises(ValueError, match="wire_dispersion"):
        SingleCoilGuitar.flex_pick(wire_dispersion=1.)
    for params in (dict(string=2), dict(string=2, stiffness=.00013)):
        v = Voice(440., 69, .42, .75, params)
        waves = [g.voice(v, RenderContext(24000, 90.), np.random.default_rng(42)) for g in (base, model)]
        assert np.array_equal(*waves) == ("stiffness" in params)


def test_wound_loss_preserves_fundamentals_plain_strings_and_attack():
    from notes.engine.dual_pickup import settled_loss

    base = SingleCoilGuitar.dual_pick(amplified=False, length_loss=1., wire_dispersion=1.)
    model = replace(base, wound_loss=1.)
    assert "wound_loss" not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    with pytest.raises(ValueError, match="length_loss"):
        replace(model, length_loss=0.)
    for bad in (True, -.2, np.inf, 1.1):
        with pytest.raises(ValueError, match="wound_loss"):
            replace(model, wound_loss=bad)
    h = np.arange(1., 57.)
    for i, key in enumerate(OPEN):
        a = settled_loss(i, h, 1.5)
        b = settled_loss(i, h, 1.5, wound_loss=1.)
        assert a[0] == b[0] and np.all(np.diff(b) > 0)
        assert np.array_equal(a, b) == (i < 3)
        ctx = RenderContext(16000, 110.)
        v = Voice(440. * 2 ** ((key - 69) / 12), key, .9, .75, dict(string=i + 1))
        x, y = [g.voice(v, ctx, np.random.default_rng(42)) for g in (base, model)]
        np.testing.assert_array_equal(x[:4801], y[:4801])
        assert np.array_equal(x, y) == (i < 3)


def test_b_string_loss_is_local_and_bounded():
    from notes.engine.dual_pickup import b_string_clock, b_string_loss

    base = SingleCoilGuitar.dual_pick(length_loss=1.)
    model = replace(base, b_string_loss=1.)
    assert "b_string_loss" not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    with pytest.raises(ValueError, match="length_loss"):
        replace(model, length_loss=0.)
    for bad in (True, -.2, np.inf, 1.1):
        with pytest.raises(ValueError, match="b_string_loss"):
            replace(model, b_string_loss=bad)
    t = np.linspace(0., 2., 2001)
    np.testing.assert_allclose(b_string_clock(t)[920:], .82)
    assert np.min(np.diff(b_string_clock(t))) > -1.e-12
    ctx = RenderContext(16000, 110.)
    for i, key in enumerate(OPEN):
        if i == 1:
            change = b_string_loss(np.arange(1., 57.)*300., 3., 2., 1.)
            assert change[0] == 0. and change.min() >= -.85
        v = Voice(440. * 2 ** ((key - 69) / 12), key, .7, .75, dict(string=i + 1))
        x, y = [g.voice(v, ctx, np.random.default_rng(42)) for g in (base, model)]
        np.testing.assert_array_equal(x[:961], y[:961])
        assert np.array_equal(x, y) == (i != 1)


def test_dual_geometry_and_loss():
    for wire, key in enumerate(OPEN):
        for fret in (0, 5, 12, 17, 22):
            r = 2 ** (fret / 12)
            f = 440 * 2 ** ((key + fret - 69) / 12)
            g, s, lift, t = modes(wire, np.arange(1.0, 57.0), r, f, None, None, 0.0)
            assert np.linalg.norm(g) == pytest.approx(0.48)
            assert np.min(s) >= 2 and np.max(lift) <= 9 and t > 0
    with pytest.raises(ValueError):
        SingleCoilGuitar(pick_model="dual")
    with pytest.raises(ValueError):
        SingleCoilGuitar.dual_pick(wire_response=1.0)


def test_dual_string_link_and_serialization():
    g = SingleCoilGuitar.dual_pick(linked_stops=True, sympathetic_model="extended", sympathetic=0.6)
    part = place([(0, Note(57, 0.23, 0.7).param(string=3)), (0.24, Note(59, 0.19, 0.68).param(string=3, legato=True))])
    s = Song(Track("lead", g)(part), seed=25, bpm=60, sample_rate=24000).compile()
    y = render_score(s).audio
    assert np.isfinite(y).all() and np.any(y)
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)
