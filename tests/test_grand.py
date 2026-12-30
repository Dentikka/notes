from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Piano, Score, Song, Track, VoicedPiano
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.grand import action, modes, prompt, tuning_ratio
from notes.engine.grand_body import soundboard
from notes.engine.hammer import struck_string


def test_frame_softness_affects_only_early_treble_response():
    model = Piano.grand()
    assert "frame_softness" not in model.to_spec()
    adjusted = replace(model, frame_softness=1.)
    assert build_instrument(adjusted.to_spec()) == adjusted
    for bad in (True, np.nan, -.1, 1.1):
        with pytest.raises(ValueError, match="frame_softness"):
            replace(model, frame_softness=bad)
    with pytest.raises(ValueError, match="frame_softness"):
        replace(adjusted, grand_body=0.)
    for key in (60, 82, 94):
        a, b = [wave(g, key=key, sr=24000) for g in (model, adjusted)]
        if key == 82:
            assert np.linalg.norm(a-b) > 0.
            np.testing.assert_array_equal(a[3600:], b[3600:])
        else:
            np.testing.assert_array_equal(a, b)


def wave(source, key=93, vel=.65, gate=.34, sr=44100, seed=121, **params):
    v = Voice(440*2**((key-69)/12), key, gate, vel, params)
    return source.voice(v, RenderContext(sr, 60.), np.random.default_rng(seed))


def test_felt_colour_controls():
    base = Piano.grand(register_model='balanced', ring_method='blocks')
    assert 'felt_colour' not in base.to_spec()
    tuned = replace(base, felt_colour=1.)
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, np.nan, -1., 1.1, '1'):
        with pytest.raises(ValueError, match='felt_colour'):
            replace(base, felt_colour=bad)
    with pytest.raises(ValueError, match='felt_colour'):
        Piano(felt_colour=.5)
    np.testing.assert_array_equal(wave(base, 75), wave(tuned, 75))
    for key, vel, sign in ((33, .18, -1), (60, .85, 1)):
        def upper(g, pitch=key, power=vel):
            x = wave(g, pitch, power, sr=24000)[:7200]
            p = abs(np.fft.rfft(x*np.hanning(len(x))))**2
            return p[450:1200].sum()/p.sum()

        assert sign*(upper(tuned)-upper(base)) > 0


def test_treble_board_controls():
    base = Piano.grand()
    assert 'treble_board' not in base.to_spec()
    for bad in (True, np.nan, -1., 1.1, '1'):
        with pytest.raises(ValueError, match='treble_board'):
            replace(base, treble_board=bad)
    with pytest.raises(ValueError, match='treble_board'):
        replace(base, grand_body=0., treble_board=1.)
    model = replace(base, treble_board=.7)
    assert build_instrument(model.to_spec()) == model
    for pitch in (50, 95):
        np.testing.assert_array_equal(wave(base, pitch), wave(model, pitch))
    assert not wave(model, 108, hammer_speed=0.).any()


@pytest.mark.parametrize('rate', [8000, 16000, 44100, 48000, 96000])
def test_treble_board_decay_and_band_limit(rate):
    def board(t):
        return soundboard(rate, rate, 105, .68, np.random.default_rng(42), bloom=1., treble_board=t)

    delta = board(1.) - board(0.)
    assert np.isfinite(delta).all()
    if rate == 8000:
        assert not delta.any()
        return
    # High board modes start 0.2 ms after contact.
    assert not delta[round(.0002*rate)+round(.88*rate):].any()
    power = abs(np.fft.rfft(delta))**2
    assert power[3500:8600].sum() > .99*power.sum() > 0.
    assert np.linalg.norm(delta[rate//4:]) < np.linalg.norm(delta[:rate//4])


@pytest.mark.parametrize('rate', [16000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize('key', [24, 69, 96, 108])
def test_direct_and_blocks_with_grand_response(rate, key):
    instrument = Piano.grand(undamped_from=None, damper_model='legacy', unison_strings=3)
    y = wave(instrument, key, sr=rate)
    assert np.isfinite(y).all() and np.std(y) > 1e-6
    np.testing.assert_allclose(y, wave(replace(instrument, ring_method='direct'), key, sr=rate),
                               atol=2e-11, rtol=1e-9)
    assert not wave(instrument, key, sr=rate, vel=0.).any()
    assert not wave(instrument, key, sr=rate, hammer_speed=0.).any()


def test_touch_voicing_scales_only_low_partials_and_preserves_forte():
    from notes.engine.grand import touch_gain

    h = np.arange(1, 21)
    changes = np.stack([touch_gain(75, v, h, 1.) for v in np.linspace(0., 1., 33)])
    assert np.all(changes > 0) and np.all(np.diff(changes, axis=0) >= 0)
    assert np.all(changes[:, :2] == 1) and np.all(changes[:, 4:] == 1)
    assert np.all(changes[0, 2:4] < .8) and np.all(changes[-1] == 1)
    base = Piano.grand(register_model='balanced')
    soft = replace(base, touch_voicing=1.)
    assert 'touch_voicing' not in base.to_spec()
    assert build_instrument(soft.to_spec()) == soft
    for key, velocity in ((48, .3), (75, .76), (91, .2)):
        np.testing.assert_array_equal(wave(base, key, velocity), wave(soft, key, velocity))
    for rate in (16000, 44100):
        x = wave(soft, 72, .29, sr=rate)
        assert np.isfinite(x).all() and not np.array_equal(x, wave(base, 72, .29, sr=rate))
        np.testing.assert_allclose(x, wave(replace(soft, ring_method='direct'), 72, .29, sr=rate), atol=1e-8)


def test_touch_voicing_rejects_invalid_modes_and_amounts():
    for amount in (True, np.nan, -1., 1.1):
        with pytest.raises(ValueError, match='touch_voicing'):
            Piano.grand(touch_voicing=amount)
    with pytest.raises(ValueError, match='touch_voicing'):
        Piano(touch_voicing=.7)
    with pytest.raises(ValueError, match='touch_voicing'):
        struck_string(440., 128, 48000, .5, touch_voicing=1.)


def test_action_changes_energy_before_readout():
    def measure(key, graduated):
        hz = 440.*2**((key-69)/12)
        mass, felt = action(key) if graduated else (1., 1.)
        info = {}
        struck_string(hz, 4096, 48000, .5, radiation=True, hammer_mass_scale=mass,
                      felt_stiffness_scale=felt, _audit=info)
        return info
    assert measure(60, True) == measure(60, False)
    high = measure(105, True)
    low = measure(105, False)
    assert high['separated'] == 1.
    assert high['contact_seconds'] < .6*low['contact_seconds']
    assert high['string_energy']/high['initial_energy'] > 100.*low['string_energy']/low['initial_energy']


@pytest.mark.parametrize('key', [96, 99, 102, 105, 108])
def test_no_reversed_top_dynamics(key):
    g = Piano.grand(undamped_from=None, damper_model='legacy')
    levels = [np.std(wave(g, key, v, gate=.12, sr=48000)[:5760])
              for v in (.12, .25, .4, .55, .7, .85, 1.)]
    assert np.all(np.diff(levels) > 0.)


def test_gain_length_and_control_contract():
    sr = 24000
    a = soundboard(sr, sr, 89., .68, np.random.default_rng(42))
    b = soundboard(sr//2, sr, 89., .68, np.random.default_rng(42))
    np.testing.assert_array_equal(a[:len(b)], b)
    assert a[0] == 0 and np.std(a[:2000]) > np.std(a[-2000:])*10
    assert not soundboard(100, sr, 81., 0., np.random.default_rng(2)).any()
    g = Piano.grand(undamped_from=None, damper_model='legacy')
    x = wave(g)
    y = wave(replace(g, grand_body=0.))
    z = wave(replace(g, grand_body=.5))
    np.testing.assert_allclose((x+y)*.5, z, atol=1e-14)
    assert np.max(abs(x-y)) > 1.e-4
    h = np.arange(1., 7.)
    gain, decay, fast = modes(87., .6, h, h*1100., 8./h, 8.)
    assert np.all(gain > 0.) and np.all(decay > 0.) and np.all(fast >= 0.)
    assert np.all(np.diff(prompt(np.linspace(0, 2, 300), fast[0], 8.)) <= 0.)


def test_scaled_action_overrides_and_legacy_spec():
    base = Piano(model='hammer_damped', ring_method='blocks')
    assert all(k not in base.to_spec() for k in ('register_model','grand_body'))
    scaled = replace(base, register_model='scaled')
    for key in [50, 72]:
        np.testing.assert_array_equal(wave(base, key), wave(scaled, key))
    np.testing.assert_array_equal(wave(base, 98), wave(scaled, 98, hammer_mass_scale=1., felt_stiffness_scale=1.))
    assert not np.array_equal(wave(base, 98), wave(scaled, 98))


def test_balanced_midrange_and_unchanged_treble():
    g = Piano.grand(undamped_from=None, damper_model='legacy')
    adjusted = replace(g, register_model='balanced')
    np.testing.assert_array_equal(wave(g, 93), wave(adjusted, 93))
    for key in (48, 60, 66, 72):
        x, y = wave(g, key), wave(adjusted, key)
        ratio = lambda z: np.std(z[:1103])/np.std(z[3308:7056])  # noqa: E731
        assert ratio(y) < ratio(x)
        np.testing.assert_allclose(y, wave(replace(adjusted, ring_method='direct'), key),
                                   atol=1e-11, rtol=1e-9)
    assert build_instrument(adjusted.to_spec()) == adjusted


@pytest.mark.parametrize('bad', [dict(register_model='scaled'), dict(register_model='missing'),
                                 dict(grand_body=.1), dict(model='hammer_damped',grand_body=-.1),
                                 dict(model='hammer_damped',grand_body=True), dict(model='hammer_damped',grand_body=4.),
                                 dict(model='hammer_damped',grand_body=np.nan)])
def test_bad_options(bad):
    with pytest.raises(ValueError):
        Piano(**bad)


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
def test_board_bloom(rate):
    base = Piano.grand(register_model="balanced")
    assert 'board_bloom' not in base.to_spec()
    model = replace(base, board_bloom=1.)
    assert build_instrument(model.to_spec()) == model
    for key in (24, 58, 76, 98):
        x = wave(model, key, sr=rate)
        assert np.isfinite(x).all() and not wave(model, key, vel=0., sr=rate).any()
        assert np.array_equal(x, wave(base, key, sr=rate)) == (key in (24, 98))
    for amount in (True, -1., 1.01, np.nan, np.inf):
        with pytest.raises(ValueError, match='board_bloom'):
            replace(base, board_bloom=amount)
    with pytest.raises(ValueError, match='board_bloom'):
        replace(base, grand_body=0., board_bloom=.5)


def test_bloom_sustain_and_prefix():
    def body(n, amount):
        return soundboard(n, 24000, 63, .67, np.random.default_rng(42), bloom=amount)
    extended = body(24000, 1.)
    np.testing.assert_array_equal(extended[:4000], body(4000, 1.))
    assert np.linalg.norm(extended[8400:]) > np.linalg.norm(body(24000, 0.)[8400:])


@pytest.mark.parametrize("key", [39, 57, 69, 70, 75, 81, 88, 89])
def test_unison_motion_and_manual_override(key):
    base = Piano.grand(register_model="balanced", damper_model="graded")
    assert 'unison_motion' not in base.to_spec()
    tuned = replace(base, unison_motion=1.)
    assert build_instrument(tuned.to_spec()) == tuned
    a = wave(tuned, key, gate=.52, sr=24000)
    assert np.isfinite(a).all()
    assert np.array_equal(a, wave(base, key, gate=.52, sr=24000)) == (key <= 69 or key >= 89)
    np.testing.assert_allclose(a, wave(replace(tuned, ring_method='direct'), key, gate=.52, sr=24000),
                               atol=2.e-11, rtol=1.e-9)
    np.testing.assert_array_equal(wave(tuned, key, unison_strings=2), wave(base, key, unison_strings=2))


def test_unison_motion_restrike_round_trip():
    for bad in (True, -1., 1.1, np.nan, np.inf):
        with pytest.raises(ValueError, match='unison_motion'):
            Piano.grand(unison_motion=bad)
    with pytest.raises(ValueError, match='unison_motion'):
        Piano(unison_motion=1.)
    piano = Piano.grand(damper_model='graded', unison_motion=.82, restrike=1.)
    notes = Note(76, .18, .64) | Note(76, .24, .55).shift(.22)
    score = Song(Track("keys", piano, sustain_pedal=((0., 1.), (.55, 0.)))(notes), sample_rate=16000).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


def test_stretch_is_relative_to_a4_and_preserves_old_scores():
    base = Piano.grand()
    tuned = replace(base, stretch_tuning=1.)
    assert 'stretch_tuning' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    ratios = [tuning_ratio(k, 1.) for k in range(21, 109)]
    assert np.all(np.diff(ratios) >= 0)
    assert ratios[0] < 1. == tuning_ratio(69, 1.) < ratios[-1]
    np.testing.assert_array_equal(wave(base, 69), wave(tuned, 69))
    for k in (36, 81, 96):
        assert tuning_ratio(k, .5)**2 == pytest.approx(tuning_ratio(k, 1.))
        freq = 442.*2**((k-69)/12.)
        v = Voice(freq, k, .22, .58, {})
        ctx = RenderContext(24000, 60., a4=442.)
        expected = replace(v, freq=freq*tuning_ratio(k, 1.))
        np.testing.assert_array_equal(tuned.voice(v, ctx, np.random.default_rng(42)),
                                      base.voice(expected, ctx, np.random.default_rng(42)))
    for bad in (True, -1., 1.5, np.nan, np.inf):
        with pytest.raises(ValueError, match='stretch_tuning'):
            replace(base, stretch_tuning=bad)
    with pytest.raises(ValueError, match='stretch_tuning'):
        Piano(stretch_tuning=.5)


@pytest.mark.parametrize('factory', [Piano, VoicedPiano])
def test_grand_pedals_and_ir(factory):
    g = factory.grand(sympathetic=.3, resonance_diffusion=1., sustain=2.)
    assert build_instrument(g.to_spec()) == g
    track = Track('keys', g, sustain_pedal=((0., 1.), (.43, 0.)))
    part = Note(72, .19, .62) | Note(94, .08, .74).shift(.08) | Note(60, 1., 0.)
    s = Song(track(part), sample_rate=24000, bpm=60., seed=721).compile()
    y = render_score(s).audio
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)
    assert np.isfinite(y).all() and np.std(y[:, :5000]) > .01
