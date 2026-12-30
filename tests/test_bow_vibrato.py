import numpy as np
import pytest
from notes import Cello, Note, Song, Track, Violin
from notes.ears import fit_bow_response, fit_bowed_note, fit_open_tuning, known_note_tuning
from notes.ears.vibrato import (
    fit_vibrato_colour,
    measure_vibrato,
    measure_vibrato_cycles,
    partial_motion,
    steady_levels,
)
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.bow_phrase import bow_fluctuations, bowed_vibrato, finger_phase, shift_envelope
from notes.ir import Score


def test_sustained_cello_motion():
    model = Cello.sostenuto()
    assert model == build_instrument(model.to_spec())
    assert "finger_smoothing" not in Cello.arco().to_spec()
    with pytest.raises(ValueError, match="finger_smoothing"):
        Cello.sostenuto(finger_smoothing=-.1)

    def signal(g, **params):
        v = Voice(220., 57, .9, .7, params)
        return g.voice(v, RenderContext(24000, 60), np.random.default_rng(7))

    normal = Cello.sostenuto(finger_smoothing=0.)
    np.testing.assert_array_equal(signal(normal), signal(model, finger_smoothing=0.))
    np.testing.assert_array_equal(signal(normal, quiet_finger=0.), signal(model, quiet_finger=0.))
    assert not np.array_equal(signal(normal), signal(model))
    t = np.arange(72000)/24000
    def motion(amount):
        return bowed_vibrato((), t, 3., .035, 5., .2, quiet=1., smoothing=amount, rng=np.random.default_rng(4))
    assert np.diff(motion(1.)).std() < .75*np.diff(motion(0.)).std()


def test_quiet_finger_delay_bounds_and_seed_isolation():
    rng = np.random.default_rng(42)
    t = np.arange(72000)/24000
    motion = bowed_vibrato((), t, 3., .06, 5., .3, quiet=1., rng=rng)
    prefix = bowed_vibrato((), t[:30000], 3., .06, 5., .3, quiet=1., rng=rng)
    np.testing.assert_array_equal(prefix, motion[:30000])
    assert not motion[:7200].any()
    assert .009 < motion.std() < .035 and abs(motion).max() < .069
    assert rng.random() == np.random.default_rng(42).random()


@pytest.mark.parametrize("model", [Cello.arco, Violin.chamber])
def test_quiet_finger_override(model):
    base = model(vibrato=.058)
    assert "quiet_finger" not in base.to_spec()
    quiet = model(vibrato=.058, quiet_finger=1.)
    assert build_instrument(quiet.to_spec()) == quiet
    with pytest.raises(ValueError):
        model(quiet_finger=1.1)

    def signal(g, **params):
        v = Voice(440., 69, .7, .6, params)
        return g.voice(v, RenderContext(24000, 60), np.random.default_rng(7))

    np.testing.assert_array_equal(signal(base), signal(quiet, quiet_finger=0.))
    np.testing.assert_array_equal(signal(base, vibrato=0.), signal(quiet, vibrato=0.))
    np.testing.assert_array_equal(signal(quiet), signal(base, quiet_finger=1.))
    assert not np.array_equal(signal(base), signal(quiet))


def test_finger_centre_delay_bounds_and_seed_isolation():
    rng = np.random.default_rng(42)
    t = np.arange(72000)/24000
    def curve(t, amount):
        return bowed_vibrato((), t, 3., .15, 5., .3, drift=amount, rng=rng)
    change = curve(t, 1.) - curve(t, 0.)
    assert not change[:7200].any()
    assert change.std() > .01 and abs(change).max() < .073
    np.testing.assert_array_equal(curve(t[:30000], 1.), curve(t, 1.)[:30000])
    assert rng.random() == np.random.default_rng(42).random()


@pytest.mark.parametrize("model", [Cello.arco, Violin.concert])
def test_slow_bow_controls(model):
    base = model(vibrato=.12)
    assert {"bow_swell", "finger_drift"}.isdisjoint(base.to_spec())
    v = Voice(220., 57, 1., .6, {})
    def signal(g):
        return g.voice(v, RenderContext(44100, 90), np.random.default_rng(7))
    np.testing.assert_array_equal(signal(model(vibrato=0.)), signal(model(vibrato=0., finger_drift=1.)))
    for key in ["finger_drift", "bow_swell"]:
        with pytest.raises(ValueError, match=key):
            model(**{key: np.nan})
        inst = model(vibrato=.12, **{key: .85})
        y = signal(inst)
        assert not np.array_equal(y, signal(base))
        np.testing.assert_array_equal(y, signal(build_instrument(inst.to_spec())))

SR = 22050


@pytest.mark.parametrize("kind,strings,keys", [("violin", "GDAE", (55, 62, 69, 76)),
                                               ("cello", "CGDA", (36, 43, 50, 57))])
def test_open_tuning_is_string_specific(kind, strings, keys):
    t = np.arange(round(SR*1.3))/SR
    expected = [10., -4., 7., -6.]
    samples = [(s, np.sin(2*np.pi*t*440*2**((key-69+c/100)/12)))
               for s, key, c in zip(strings, keys, expected, strict=True)]
    offsets = fit_open_tuning(kind, samples[::-1], SR)
    np.testing.assert_allclose(offsets, expected, atol=.02)
    with pytest.raises(ValueError, match="reliable"):
        fit_open_tuning(kind, samples[1:], SR)
    factory = Violin.concert if kind == "violin" else Cello.arco
    assert "open_tuning" not in factory().to_spec()
    for bad in ([1.], [True]*4, [np.nan]*4, [51.]*4):
        with pytest.raises(ValueError, match="open_tuning"):
            factory(open_tuning=bad)
    key = keys[2]
    hz = 440.*2**((key-69)/12.)
    def play(string, tuning):
        inst = factory(vibrato=0., bow_texture=0., open_tuning=tuning)
        params = {kind+"_string": string}
        v = Voice(hz, key, 1.3, .65, params)
        return inst.voice(v, RenderContext(SR, 60), np.random.default_rng(42))
    np.testing.assert_array_equal(play(strings[1], ()), play(strings[1], offsets))
    original, adjusted = [known_note_tuning(play(strings[2], value), SR, hz, start=.35, end=1.1)
                          for value in ((), offsets)]
    assert original.reliable and adjusted.reliable
    assert 1200*np.log2(adjusted.f0/original.f0) == pytest.approx(expected[2], abs=.2)


@pytest.mark.parametrize("cls,key,param,lower", [(Cello.arco, 57, "cello_string", "D"),
                                                 (Violin.concert, 69, "violin_string", "D")])
def test_open_vibrato_respects_played_string(cls, key, param, lower):
    assert "open_vibrato" not in cls().to_spec()
    with pytest.raises(ValueError, match="open_vibrato"):
        cls(open_vibrato=-.1)

    def play(amount, wire, depth=.15):
        source = cls(vibrato=depth, vibrato_wander=1., vibrato_colour=1., open_vibrato=amount)
        line = Note(key, .9, .65).param(**{param: wire})
        score = Song(Track("lead", source)(line), bpm=60., sample_rate=16000, loudness=None).compile()
        return render_score(Score.from_json(score.to_json())).audio

    np.testing.assert_array_equal(play(1., lower), play(0., lower))
    np.testing.assert_array_equal(play(0., "A"), play(1., "A", 0.))
    np.testing.assert_array_equal(play(0., "auto"), play(0., "A"))
    assert not np.array_equal(play(1., "A"), play(0., "A"))


def test_open_vibrato_releases_on_the_same_pitch():
    a = Note(69, 1., .65)
    line = (a.param(violin_string="D")+a.param(violin_string="A")).slur()
    def play(amount):
        source = Violin.concert(vibrato=.15, open_vibrato=amount)
        score = Song(Track("part", source)(line), bpm=60., sample_rate=16000, loudness=None).compile()
        return render_score(score).audio[0]
    original, eased = play(1.), play(0.)
    np.testing.assert_array_equal(original[:14400], eased[:14400])
    # Compare the held note, excluding independently trimmed tails.
    assert np.linalg.norm(original[17000:32000]-eased[17000:32000]) > .01


def test_shift_depth_never_compounds_and_ignores_repeated_pitch():
    t = np.linspace(0., 4., 4001)
    points = ((1., 0., .6), (1.1, 2., .7), (1.2, 2., .7), (1.3, 5., .6))
    y = shift_envelope(t, points, 1.)
    assert y[0] == y[-1] == 1.
    assert y[1050] == y[1250] == y.min() == .5
    assert np.max(abs(np.diff(y))) < .002
    np.testing.assert_array_equal(shift_envelope(t, points[1:3], 1.), np.ones_like(t))
    np.testing.assert_array_equal(shift_envelope(t, points[:2], 1., depths=[0., 1.]), np.ones_like(t))


@pytest.mark.parametrize("cls,key", [(Cello.arco, 50), (Violin.concert, 70)])
def test_shift_vibrato_is_local_and_keeps_score(cls, key):
    a, b = Note(key, 1.2), Note(key+5, 1.2)
    def play(amount, line, depth=.15):
        source = cls(vibrato=depth, vibrato_colour=1., shift_vibrato=amount)
        score = Song(Track("lead", source)(line), bpm=60., sample_rate=16000, loudness=None).compile()
        return render_score(Score.from_json(score.to_json())).audio
    assert "shift_vibrato" not in cls().to_spec()
    with pytest.raises(ValueError, match="shift_vibrato"):
        cls(shift_vibrato=np.nan)
    line = (a+b).slur()
    wire = "violin_string" if key == 70 else "cello_string"
    first, second = ("D", "A") if key == 70 else ("G", "D")
    crossing = (a.param(**{wire: first})+b.param(**{wire: second})).slur()
    np.testing.assert_array_equal(play(0., crossing), play(1., crossing))
    for music, depth in [(a, .15), (line, 0.), ((a+a).slur(), .15)]:
        np.testing.assert_array_equal(play(0., music, depth), play(1., music, depth))
    x, y = play(0., line), play(1., line)
    np.testing.assert_array_equal(x[:, :8000], y[:, :8000])
    assert np.linalg.norm(x[:, 16000:20000]-y[:, 16000:20000]) > .01


def test_steady_relative_levels_and_pitch_guard():
    t = np.arange(SR)/SR
    phase = 2*np.pi*220*t
    x = np.sin(phase)+.5*np.sin(2*phase)+.25*np.sin(3*phase)
    for scale in (.01, .8):
        np.testing.assert_allclose(steady_levels(scale*x, SR, 220., count=3), [0., -6.02, -12.04], atol=.05)
    for bad in (x[:500], x*0, x*np.nan, np.stack((x, x))):
        with pytest.raises(ValueError):
            steady_levels(bad, SR, 220.)
    with pytest.raises(ValueError, match="pitch"):
        steady_levels(x, SR, 247.)


@pytest.mark.parametrize("cls,key", [(Cello.arco, 50), (Violin.concert, 68)])
def test_fit_without_vibrato_on_steady_notes(cls, key):
    source = cls(vibrato=0.)
    hz = 440.*2**((key-69)/12)
    def play(seed, **params):
        v = Voice(hz, key, 1.65, .6, params)
        return source.voice(v, RenderContext(SR, 60.), np.random.default_rng(seed))[:round(SR*1.65)]
    audio = play(66, partial_gain_points=((0., 1., .42, 2.45, .55),))
    rows = fit_bow_response(source, [(key, .6, audio)], SR, steady=True, count=4)
    assert rows[0][:2] == (key, .6)
    ref = np.array(steady_levels(audio, SR, hz, count=4))
    def error(**kwargs):
        return np.linalg.norm(ref-steady_levels(play(86, **kwargs), SR, hz, count=4))
    assert error(bow_response=rows) < error()
    take = (key, .6, audio)
    other = (key, .6, play(22))
    pooled = fit_bow_response(source, [take, other, take], SR, steady=True, pool_repeats=True, count=4)
    assert pooled == rows
    with pytest.raises(ValueError, match="boolean"):
        fit_bow_response(source, [(key, .6, audio)], SR, steady=1)


@pytest.mark.parametrize("cls,key", [(Cello.arco, 50), (Violin.concert, 68)])
def test_spectrum_fit_reduces_level_error_on_another_rate(cls, key):
    source = cls(vibrato=.15)
    hz = 440.*2**((key-69)/12)
    target = ((0., 1., .42, 2.45, .55),)

    def play(rate, seed, **controls):
        voice = Voice(hz, key, 2., .65, dict(vibrato_rate=rate, **controls))
        return source.voice(voice, RenderContext(SR, 60), np.random.default_rng(seed))[:2*SR]

    audio = play(5., 62, partial_gain_points=target)
    fitted = fit_bowed_note(source, audio, SR, key, count=4, fit_spectrum=True)
    rows = fit_bow_response(source, [(key, .65, audio)], SR, count=4)
    assert rows[0][:2] == (key, .65)
    assert max(map(abs, rows[0][2:])) <= 12.0001
    # A response table replaces factory voicing (Cello.arco has one).
    # Per-note gains instead multiply the existing factory voicing.
    bare = fit_bowed_note(cls(vibrato=.15, bow_response=()), audio, SR, key, count=4, fit_spectrum=True)
    np.testing.assert_allclose(10**(np.array(rows[0][2:])/20), bare["partial_gain_points"][0][1:])

    def levels(**params):
        return np.array([p.relative_db for p in partial_motion(play(6., 382, **params), SR, hz, count=4)])

    goal = levels(partial_gain_points=target)
    assert np.linalg.norm(levels(bow_response=rows)-goal) < np.linalg.norm(levels()-goal)
    adjusted = levels(partial_gain_points=fitted["partial_gain_points"])
    assert np.linalg.norm(adjusted-goal) < np.linalg.norm(levels()-goal)
    note = Note(key, .8, .65).param(**fitted)
    score = Song(Track("lead", source)(note), sample_rate=SR).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    with pytest.raises(ValueError, match="at least one"):
        fit_bow_response(source, [], SR)
    with pytest.raises(ValueError, match="boolean"):
        fit_bowed_note(source, audio, SR, key, fit_spectrum=1)


def test_fluctuation_prefix_bounds_and_rng():
    rng = np.random.default_rng(42)
    _, a = bow_fluctuations(np.arange(2*SR)/SR, 24, 1., rng)
    _, b = bow_fluctuations(np.arange(SR)/SR, 12, 1., rng)
    assert rng.normal() == np.random.default_rng(42).normal()
    np.testing.assert_array_equal(np.array(a)[:12, :len(b[0])], b)
    assert np.max(abs(20*np.log10(a))) < 5.001
    assert np.std(a[0]) < np.std(a[10])


@pytest.mark.parametrize("cls,key", [(Cello.arco, 50), (Violin.concert, 68)])
def test_residual_bow_motion(cls, key):
    def play(amount, **params):
        source = cls(vibrato=.12, vibrato_rate=5., bow_fluctuation=amount)
        v = Voice(hz, key, 2.4, .65, params)
        return source.voice(v, RenderContext(SR, 60), np.random.default_rng(17))[:round(2.4*SR)]
    hz = 440.*2**((key-69)/12)
    assert "bow_fluctuation" not in cls().to_spec()
    a, b = play(0.), play(1.)
    np.testing.assert_array_equal(a, play(1., bow_fluctuation=0.))
    np.testing.assert_array_equal(b, play(0., bow_fluctuation=1.))
    spread = [np.median([p.residual_db for p in partial_motion(y, SR, hz)]) for y in (a, b)]
    assert spread[1] > spread[0]+.3
    score = Song(Track("lead", cls(bow_fluctuation=.8))(Note(key, .6)), sample_rate=SR).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    for bad in (True, np.nan, -.1, 1.01):
        with pytest.raises(ValueError, match="bow_fluctuation"):
            cls(bow_fluctuation=bad)


@pytest.mark.parametrize("cls,key", [(Cello.arco, 50), (Violin.concert, 68)])
def test_automatic_bowed_note_fit_and_replay(cls, key):
    source = cls(vibrato=.16, vibrato_rate=5.1, vibrato_colour=1.)
    voice = Voice(440*2**((key-69)/12), key, 2.4, .65, {})
    audio = source.voice(voice, RenderContext(SR, 60), np.random.default_rng(42))[:round(2.4*SR)]
    params = fit_bowed_note(source, audio, SR, key)
    assert params.keys() == {"vibrato", "vibrato_rate", "vibrato_colour"}
    assert params["vibrato_rate"] == pytest.approx(5.1, abs=.2)
    assert len(params["vibrato_colour"]) == 12
    assert params == fit_bowed_note(source, audio, SR, key)
    note = Note(key, .85, .65).param(**params)
    score = Song(Track("lead", cls())(note), bpm=60., sample_rate=SR).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    with pytest.raises(ValueError, match="cycles"):
        fit_bowed_note(source, np.zeros_like(audio), SR, key)


def test_partial_motion_tracks_a_moving_carrier_and_signed_slopes():
    t = np.arange(3*SR)/SR
    swing = np.sin(2*np.pi*5.2*t)
    phase = 2*np.pi*np.cumsum(220.*np.exp2(swing/120.))/SR
    x = np.cos(phase)+.42*np.sin(2*phase)*10.**(2*swing/20.)+.23*np.cos(3*phase)*10.**(-swing/20.)
    a = partial_motion(x, SR, 220., count=3)
    assert abs(a[0].slope_db) < .1
    assert a[1].slope_db == pytest.approx(2., abs=.25)
    assert a[2].slope_db == pytest.approx(-1., abs=.15)
    slopes = fit_vibrato_colour(x, SR, 220., count=3)
    assert slopes[1] > 1. and slopes[2] < -.5
    assert fit_vibrato_colour(x, SR, 220., count=3, baseline=x) == (0., 0., 0.)
    with pytest.raises(ValueError, match="baseline"):
        fit_vibrato_colour(x, SR, 220., baseline=np.zeros(2*SR))
    with pytest.raises(ValueError, match='cycles'):
        fit_vibrato_colour(np.zeros(2*SR), SR, 220.)


def test_colour_residual_subtracts_the_existing_body_motion():
    def tone(seconds, shift, slope):
        t = np.arange(round(seconds*SR))/SR
        swing = np.sin(2*np.pi*5.2*t+shift)
        phase = 2*np.pi*np.cumsum(220.*np.exp2(swing/120.))/SR
        return np.cos(phase)+.42*np.sin(2*phase)*10.**(slope*swing/20.)

    ref = tone(3., .1, 1.8)
    for existing in (-1.2, 1., 2.8):
        control = fit_vibrato_colour(ref, SR, 220., count=2, baseline=tone(2.5, 1.6, existing))
        assert control[1] == pytest.approx(1.8-existing, abs=.2)
    assert fit_vibrato_colour(ref, SR, 220., count=2, baseline=tone(2.5, .2, -4.))[1] == 4.


@pytest.mark.parametrize("cls", [Violin.concert, Cello.arco])
def test_vibrato_colour_is_local_to_finger_motion(cls):
    def play(amount, **params):
        source = cls(vibrato=.12, vibrato_colour=amount)
        voice = Voice(220., 57, .85, .7, params)
        return source.voice(voice, RenderContext(SR, 60), np.random.default_rng(128))

    dry = play(0.)
    for amount in (1., (.75, -1.5, 0.)):
        wet = play(amount)
        assert np.isfinite(wet).all() and np.std(wet-dry) > 1.e-5
        np.testing.assert_array_equal(wet, play(0., vibrato_colour=amount))
        np.testing.assert_array_equal(dry, play(amount, vibrato_colour=0.))
        np.testing.assert_array_equal(play(0., vibrato=0., slide=-2.), play(amount, vibrato=0., slide=-2.))
    for bad in [True, -1., 1.1, (), (np.inf,), (4.1,), (1.,)*28]:
        with pytest.raises(ValueError, match="vibrato_colour"):
            cls(vibrato_colour=bad)


def test_finger_phase_is_smooth_bounded_and_independent_of_bow_noise():
    phase = np.linspace(0., 500., 100001)
    rng = np.random.default_rng(128)
    warped = finger_phase(phase, 1., rng)
    assert warped[0] == 0. and np.max(abs(warped-phase)) < .55
    ratio = np.diff(warped)/np.diff(phase)
    assert np.min(ratio) > .929 and np.max(ratio) < 1.071 and np.std(ratio) > .01
    np.testing.assert_array_equal(warped[:120], finger_phase(phase[:120], 1., rng))
    assert rng.normal() == np.random.default_rng(128).normal()


@pytest.mark.parametrize("cls,key", [(Cello, 45), (Violin, 69)])
def test_cycle_detection_and_bypass(cls, key):
    hz = 440.*2**((key-69)/12)
    def play(amount, **kw):
        source = cls(vibrato=.18, vibrato_rate=5., vibrato_wander=amount)
        v = Voice(hz, key, 2.8, .7, kw)
        return source.voice(v, RenderContext(SR, 60), np.random.default_rng(47))
    base = play(0.)
    new = play(1.)
    np.testing.assert_array_equal(base, play(1., vibrato_wander=0.))
    np.testing.assert_array_equal(new[:round(.2*SR)], base[:round(.2*SR)])
    fixed, varied = [measure_vibrato_cycles(y[SR//2:round(2.7*SR)], SR, hz) for y in (base, new)]
    assert fixed.count >= 8 and varied.count >= 8
    assert varied.rate_hz == pytest.approx(5., abs=.3)
    assert varied.depth_cents == pytest.approx(fixed.depth_cents, abs=1.)
    assert varied.rate_change_hz > fixed.rate_change_hz+.03
    assert measure_vibrato_cycles(play(1., vibrato=0.), SR, hz) is None


def test_finger_controls_validate():
    for bad in (True, 1., 5., np.nan):
        with pytest.raises(ValueError, match='min_rate'):
            measure_vibrato_cycles(np.zeros(2*SR), SR, 110., min_rate=bad)
    with pytest.raises(ValueError):
        measure_vibrato_cycles(np.ones(100), SR, 110.)
    assert measure_vibrato_cycles(np.zeros(2*SR), SR, 110.) is None
    assert 'vibrato_wander' not in Cello().to_spec()
    for x in (True, -.1, 1.1, np.nan):
        with pytest.raises(ValueError, match='vibrato_wander'):
            Cello(vibrato_wander=x)


def test_slow_vibrato_cycles():
    t = np.arange(5*SR)/SR
    hz = 220.*np.exp2(.15*np.sin(2*np.pi*2.15*t)/12.)
    x = np.sin(np.cumsum(hz)*2*np.pi/SR)
    assert measure_vibrato_cycles(x, SR, 220.) is None
    q = measure_vibrato_cycles(x, SR, 220., min_rate=1.6)
    assert q.rate_hz == pytest.approx(2.15, abs=.05)
    assert q.depth_cents == pytest.approx(15., abs=3.)


def test_linear_speed_ramp_integrates_phase_and_holds_into_release():
    time = np.arange(2*SR)/SR
    result = bowed_vibrato(((0., 1., 1.), (1., 1., 1.5)), time, 1., .2, 4., 0.)
    cycles = np.where(time < 1., 4*time+time**2, 5+6*(time-1))
    np.testing.assert_allclose(result, .2*np.sin(2*np.pi*cycles), atol=1e-10)


@pytest.mark.parametrize('cls,hz', [(Violin, 440.), (Cello, 110.)])
def test_measured_vibrato_and_nonvibrato_control(cls, hz):
    profile = ((0., 1., 1.), (1., 1., 1.))
    v = Voice(hz, 69., 2., .7, {})
    for depth in (0., .18):
        source = cls(vibrato_profile=profile, vibrato_rate=5.8, vibrato=depth)
        wave = source.voice(v, RenderContext(SR, 60), np.random.default_rng(42))
        windows = measure_vibrato(wave, SR, hz, start=.15, end=2.)
        for w in windows:
            if depth:
                assert w.rate_hz == pytest.approx(5.8, abs=.12)
                assert w.depth_cents == pytest.approx(18., abs=1.5)
            else:
                assert w.rate_hz is None and w.depth_cents is None


def test_profile_survives_slur_json_and_per_note_bypass():
    inst = Cello(vibrato_profile=((0., 0., .8), (.35, 1., 1.), (1., .3, 1.15)), vibrato_wander=.7,
                 vibrato_colour=(.3, -.5))
    phrase = (Note(48, .6) + Note(53, .9)).slur()
    score = Song(Track('vc', inst)(phrase), sample_rate=16000).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    v = Voice(110., 45., .8, .65, {'vibrato_profile': [], 'vibrato_wander': 0., 'vibrato_colour': 0.})
    a, b = [s.voice(v, RenderContext(16000, 60), np.random.default_rng(7)) for s in (inst, Cello())]
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('profile', [((.5, 1, 1), (.5, .2, 1)), ((0, -1, 1),), ((1, 0, np.nan),), ((0, 0, 0),)])
def test_bad_profiles(profile):
    with pytest.raises(ValueError, match='vibrato_profile'):
        Violin(vibrato_profile=profile)
