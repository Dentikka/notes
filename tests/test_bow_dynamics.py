import runpy
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from notes import Cello, Note, Rest, Song, Track, Violin, cat
from notes.ears import bow_spread, fit_bow_contour, fit_bow_treble, fit_bow_variation
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.bow_phrase import bow_levels, bow_phrases
from notes.ir import Score

PATH = ((0., -10.), (.5, 3.), (1., -4.))


def voice(inst, rate=16000, **params):
    rng = np.random.default_rng(42)
    v = Voice(250., 59., 1., .64, params)
    return inst.voice(v, RenderContext(rate, 60), rng), rng.random()


@pytest.mark.parametrize("cls", [Violin, Cello])
def test_independent_bow_colour(cls):
    base = cls()
    assert "bow_colour" not in base.to_spec()
    inst = replace(base, bow_colour=((0., -1.), (1., 1.)))
    assert build_instrument(inst.to_spec()) == inst
    before, state = voice(base)
    after, other = voice(inst)
    assert other == state and not np.array_equal(before, after)
    np.testing.assert_array_equal(before, voice(inst, bow_colour=())[0])
    for bad in [((0., 4.1),), ((1., 0.), (0., 0.)), ((0., np.nan),)]:
        with pytest.raises(ValueError, match="bow_colour"):
            voice(base, bow_colour=bad)


def test_fit_independent_bow_contour(tmp_path):
    sr = 24000
    t = np.arange(sr*2)/sr
    low, high = (np.sin(2*np.pi*f*t) for f in (220., 2640.))
    preview = low+.08*high
    target = low*(1.+t)+.08*high
    result = fit_bow_contour(np.pad(target*.03, (sr, 0)), preview, sr, 1.5)
    repeat = fit_bow_contour(target, preview, sr, 1.5, repeats=[preview, -preview])
    for key in ("bow_colour", "bow_dynamics"):
        np.testing.assert_allclose(result[key], repeat[key], atol=1.e-9)
    stroke = cat(Note(52, .75), Note(53, .75)).slur("rise").param(**repeat)
    score = Song(Track("test", Cello.arco())(stroke), sample_rate=24000).compile()
    path = tmp_path / "rise.json"
    score.to_json(path)
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(path)).audio)
    assert result["bow_dynamics"][0][1] < 0 < result["bow_dynamics"][-1][1]
    assert result["bow_colour"][0][1] > 0 > result["bow_colour"][-1][1]
    assert result["bow_tilt"] == 0.
    for x in [target*0, target[:100], target*np.nan, target[None], np.r_[target[:5000], t*0]]:
        with pytest.raises(ValueError):
            fit_bow_contour(x, preview, sr, 1.5)


def test_treble_band_independence():
    from notes.engine.bow_phrase import bow_treble

    sr = 24000
    t = np.arange(2*sr)/sr
    low, edge, air = [np.sin(2*np.pi*f*t) for f in (330., 5100., 9300.)]
    dry = low+.05*(edge+air)
    target = low+.05*(edge*(.5+t)+air*(2.-.7*t))
    opts = fit_bow_treble(target, dry, sr, 1.8)
    assert opts['bow_edge'][0][1] < 0 < opts['bow_edge'][-1][1]
    assert opts['bow_air'][0][1] > 0 > opts['bow_air'][-1][1]
    adjusted = bow_treble(dry, sr, np.full(len(t), -6.), np.full(len(t), 6.))
    ratios = [np.dot(adjusted, tone)/np.dot(dry, tone) for tone in (low, edge, air)]
    assert ratios[0] == pytest.approx(1., abs=.001)
    assert ratios[1] < .6 and ratios[2] > 1.9
    with pytest.raises(ValueError):
        fit_bow_treble(target, dry, 16000, 1.8)
    for instrument in (Cello, Violin):
        base = instrument()
        assert 'bow_air' not in base.to_spec() and 'bow_edge' not in base.to_spec()
        tuned = replace(base, **opts)
        assert build_instrument(tuned.to_spec()) == tuned
        x, seed = voice(tuned, sr)
        y, other = voice(base, sr, **opts)
        assert seed == other and np.isfinite(x).all()
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(voice(base, sr)[0], voice(tuned, sr, bow_edge=(), bow_air=())[0])


def test_harmonic_entry_ignores_rumble():
    sr = 24000
    t = np.arange(sr*2)/sr
    tone = np.sin(2*np.pi*440*t)+(.4+.1*np.sin(2*np.pi*6*t))*np.sin(2*np.pi*880*t)
    dry = tone*(t > .6)
    low = np.cos(2*np.pi*20*t)
    a = bow_spread(dry, sr, 69)
    assert a[1] > 1.
    np.testing.assert_allclose(a, bow_spread(.2*dry+low, sr, 69), atol=.003)
    for bad in [low, dry[:sr], dry[None], dry*np.nan, dry*0]:
        with pytest.raises(ValueError):
            bow_spread(bad, sr, 69)
    with pytest.raises(ValueError, match="Nyquist"):
        bow_spread(dry, sr, 105, count=8)


@pytest.mark.parametrize("base", [Cello.arco(bow_fluctuation=.5), Violin.chamber()])
def test_variation_layers_follow_touch_without_reseeding(base):
    from notes.engine.bow_phrase import layered_variation

    quiet = ((56, .5, 1.), (60, 1., 1.))
    strong = ((58, 2., 2.), (62, 2., .5))
    layers = ((.4, quiet), (.8, strong))
    keys = np.array([56., 58., 62., 82.])
    touch = np.array([.1, .6, .9, .8])
    np.testing.assert_allclose(layered_variation(layers, keys, touch, 4),
                               [[.5, 1.], [1.375, 1.5], [2., .5], [1., 1.]])
    assert 'bow_variation_layers' not in base.to_spec()
    tuned = replace(base, bow_variation_layers=layers)
    assert build_instrument(tuned.to_spec()) == tuned
    before, state = voice(base)
    after, other = voice(tuned)
    assert state == other and not np.array_equal(before, after)
    single = replace(base, bow_variation_layers=((.4, quiet),))
    np.testing.assert_array_equal(voice(single)[0], voice(replace(base, bow_variation=quiet))[0])
    phrase = cat(Note(56, .5, .25), Note(62, .7, .9)).slur('layered')
    s = Song(Track('bow', tuned)(phrase), sample_rate=16000).compile()
    assert np.isfinite(render_score(s).audio).all()
    for bad in (None, [(True, quiet)], [(np.nan, quiet)], [(1., ())], layers[::-1],
                ((.4, quiet), (.6, ((60, 1.),))), ((.4, quiet),)*2):
        with pytest.raises(ValueError, match='bow_variation_layers'):
            replace(base, bow_variation_layers=bad)
    with pytest.raises(ValueError, match='bow_variation_layers'):
        replace(tuned, bow_variation=quiet)


def test_bow_variation_fit_and_linked_replay():
    from notes.engine.bow_phrase import variation_scale

    keys = [60, 62, 64]
    profile = fit_bow_variation(keys, np.array([[.2, 1.2]]*3), np.full((3, 2), .6))
    assert profile[0][1] < 1 < profile[0][2]
    x = variation_scale(profile, np.array([56., 58., 60., 68.]), 3)
    np.testing.assert_allclose(x[[0, 3]], 1.)
    np.testing.assert_allclose(x[1], .5*(x[0]+x[2]))
    with pytest.raises(ValueError):
        fit_bow_variation(keys, np.full((3, 2), np.nan), np.ones((3, 2)))
    for base in (Violin.concert(bow_texture=.7, bow_fluctuation=.5), Cello.arco(bow_fluctuation=.5)):
        assert 'bow_variation' not in base.to_spec()
        for bad in [((54, np.inf),), ((54, -1),), ((54, 2), (54, 1)), ((60, 1), (64, 1, 2))]:
            with pytest.raises(ValueError, match='bow_variation'):
                replace(base, bow_variation=bad)
        tuned = replace(base, bow_variation=profile)
        assert build_instrument(tuned.to_spec()) == tuned
        plain, state = voice(base)
        result, other = voice(tuned)
        assert other == state and not np.array_equal(plain, result)
        phrase = cat(Note(60, .4), Note(64, .5)).slur("rise")
        song = Song(Track("test", tuned)(phrase), sample_rate=24000)
        assert np.isfinite(render_score(song.compile()).audio).all()


@pytest.mark.parametrize('cls', [Violin, Cello])
@pytest.mark.parametrize('rate', [8000, 16000, 44100, 48000])
def test_bypass_reset_rng_and_release(cls, rate):
    base = cls()
    active = replace(base, bow_dynamics=PATH)
    old, draw = voice(base, rate)
    for inst, profile in [(base, [(0, 0), (1, 0)]), (active, []), (base, [])]:
        wave, other = voice(inst, rate, bow_dynamics=profile)
        np.testing.assert_array_equal(wave, old)
        assert draw == other
    new, other = voice(active, rate)
    assert draw == other and np.isfinite(new).all() and not np.array_equal(new, old)
    level, _ = voice(active, rate, bow_tilt=0., bow_noise_response=0.)
    time = np.arange(len(old))/rate
    db = np.interp(time, [0., .5, 1.], [-10., 3., -4.])
    np.testing.assert_allclose(level, old*10**(db/20), atol=1e-14)
    assert db[-1] == -4. and new[-1] == 0.


def test_harmonic_tilt_matches_octave_law_and_preserves_partial_power():
    # 250 Hz gives an integer number of cycles in this 400 ms window.
    inst = Violin(vibrato=0., bow_noise=0., bow_tilt=.25,
                  bow_response=((59., .64, 0., -4., 3.),), partial_gain_points=((0., 1., .8),))
    spectra = []
    for db in (0., 8.):
        x, _ = voice(inst, bow_dynamics=((0., db),))
        fft = abs(np.fft.rfft(x[8000:14400]*np.hanning(6400)))
        spectra.append(fft[100:3001:100])
    a, b = spectra
    assert 20*np.log10(b[3]*a[0]/(a[3]*b[0])) == pytest.approx(4., abs=.001)
    assert 20*np.log10(np.linalg.norm(b)/np.linalg.norm(a)) == pytest.approx(8., abs=.001)


def test_relative_noise_response_independent_of_harmonic_level():
    inst = Cello(bow_noise=.1, bow_noise_response=.5, vibrato=0.)
    noise = []
    for db in (0., -8.):
        params = dict(bow_dynamics=((0., db),))
        a, _ = voice(inst, **params)
        b, _ = voice(inst, bow_noise=0., **params)
        noise.append(a-b)
    np.testing.assert_allclose(noise[1], noise[0]*10**(-4./20), atol=1e-14)


def test_slur_profile_spans_tempo_changes_then_restarts_after_rest(tmp_path):
    points = [[0, -12], [Fraction(1, 2), 0], [1, -6]]
    part = cat(Note(55, 1., .6), Note(62, 1., .8), Rest(.5), Note(60, .5, .5)).slur().bow_dynamics(points)
    points[0][1] = 2.
    s = Song(Track('lead', Violin())(part), tempo=[(0, 60), (1, 120)], sample_rate=16000, loudness=None).compile()
    first, last = bow_phrases(s.events, s.tempo_map())
    assert len(s.events) == 3 and first.dur == 2 and last.time == Fraction(5, 2)
    assert first.param('bow_dynamics') == last.param('bow_dynamics')
    time = np.array([0., .75, 1., 1.5, 1.65])
    profile = bow_levels(first.param('bow_dynamics'), time, s.tempo_map().seconds(first.end))
    np.testing.assert_allclose(profile, [-12., 0., -2., -6., -6.])
    path = tmp_path/'s.json'
    s.to_json(path)
    y = render_score(s).audio
    np.testing.assert_array_equal(y, render_score(Score.from_json(path)).audio)
    assert np.isfinite(y).all()


@pytest.mark.parametrize('bad', [None, [[0, -40]], [[0, 13]], [[0, np.nan]], [[.2, 0], [.2, 1]],
                                 [[True, 1]], [[.2, '0']], [[1.1, 0]], [[0., 1., 2.]], [[0., 1.]]*33])
def test_invalid_curve_rejected_in_dsl_instrument_and_voice(bad):
    with pytest.raises(ValueError, match='bow_dynamics'):
        Note(59, 1.).bow_dynamics(bad)
    with pytest.raises(ValueError, match='bow_dynamics'):
        Violin(bow_dynamics=bad)
    with pytest.raises(ValueError, match='bow_dynamics'):
        voice(Cello(), bow_dynamics=bad)


@pytest.mark.parametrize('key', ['bow_tilt', 'bow_noise_response'])
@pytest.mark.parametrize('value', [True, -1., 1.1, np.inf, np.nan])
def test_invalid_response_rejected_in_instrument_and_voice(key, value):
    with pytest.raises(ValueError, match=key):
        Violin(**{key: value})
    with pytest.raises(ValueError, match=key):
        voice(Cello(), **{key: value})


def test_audit_identifies_known_harmonic_movement_in_both_directions():
    audit = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'bow_dynamics_audit.py'))
    sr = audit['SR']
    t = np.arange(2*sr)/sr
    wave = sum(.2/k*10**((1.+.2*np.log2(k))*t/2.)*np.sin(2*np.pi*220*k*t) for k in range(1, 8))
    f, support = audit['tuning'](wave, 220.)
    assert f == pytest.approx(220., abs=.3) and support == 7
    keep = np.arange(16) < 7
    for direction, data in [('up', wave), ('down', wave[::-1])]:
        target = audit['features'](data, 220.)
        errors, values, _ = audit['metrics'](target, target, keep, direction)
        assert all(error == 0 for error in errors.values())
        assert values['level'] > 12. and values['tilt'] == pytest.approx(2.8, abs=.05)
    with pytest.raises(ValueError):
        audit['interval'](np.zeros(sr), 'up')
