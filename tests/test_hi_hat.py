import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import Note, RockKit, Song, Track, place
from notes.engine import RenderContext, Voice, render_score
from notes.engine.hi_hat import damp_plate
from notes.engine.mixer import _render_voices
from notes.ir import Score

KIT = RockKit(hat_model='plates')


def hit(pitch, kit=KIT, sr=44100, seed=27, **params):
    voice = Voice(300., pitch, .05, .72, params)
    return kit.voice(voice, RenderContext(sr, 60), np.random.default_rng(seed))


def test_stick_dynamics_are_monotone_and_keep_velocity_extremes():
    from notes.engine.dsp import vel_gain
    from notes.engine.hi_hat import stick_gain

    for gap in (0., .3, .7, 1.):
        for amount in (.25, 1.):
            curve = [vel_gain(v)*stick_gain(v, gap, amount) for v in np.linspace(0., 1., 1025)]
            assert curve[0] == 0. and curve[-1] == 1.
            assert min(np.diff(curve)) > 0.


@pytest.mark.parametrize("model", ["plates", "long_ring"])
def test_hat_touch_scales_without_retiming_or_recolouring(model):
    from notes.engine import build_instrument

    base = replace(KIT, hat_model=model)
    kit = replace(base, hat_touch=1.)
    assert 'hat_touch' not in base.to_spec()
    assert build_instrument(kit.to_spec()) == kit
    for pitch in (36, 44, 49):
        np.testing.assert_array_equal(hit(pitch, base), hit(pitch, kit))
        with pytest.raises(ValueError, match="hat_touch"):
            hit(pitch, kit, hat_touch=.5)
    for gap in (0., .4, 1.):
        x = hit(42, kit, hat_openness=gap)
        y = hit(42, kit, hat_openness=gap, hat_touch=0.)
        np.testing.assert_array_equal(y, hit(42, base, hat_openness=gap))
        assert np.linalg.norm(x) > np.linalg.norm(y)
        np.testing.assert_allclose(x/abs(x).max(), y/abs(y).max(), atol=1e-12)
    for bad in (True, -1., 1.1, np.nan):
        with pytest.raises(ValueError, match="hat_touch"):
            replace(base, hat_touch=bad)
    with pytest.raises(ValueError, match="hat_touch"):
        RockKit(hat_touch=1.)


@pytest.mark.parametrize("model", ["plates", "long_ring"])
def test_plate_contact_only_on_closed_or_part_open_hits(model):
    base = replace(KIT, hat_model=model)
    kit = replace(base, hat_contact=1.)
    assert "hat_contact" not in base.to_spec()
    assert kit.to_spec()["hat_contact"] == 1.
    for pitch in (36, 44, 46):
        np.testing.assert_array_equal(hit(pitch, kit), hit(pitch, base))
    for sr in (8000, 24000, 44100, 96000):
        for gap in (0., .375):
            a, b = [hit(42, k, sr, hat_openness=gap) for k in (base, kit)]
            assert len(a) == len(b) and np.isfinite(b).all()
            assert np.linalg.norm(a-b) > 0.
            np.testing.assert_array_equal(b, hit(42, kit, sr, hat_openness=gap))
    for value in (True, np.nan, 1.1, -.1):
        with pytest.raises(ValueError, match="hat_contact"):
            replace(base, hat_contact=value)
    with pytest.raises(ValueError, match="hat_contact"):
        RockKit(hat_contact=1.)


@pytest.mark.parametrize('rate', [8000, 16000, 22050, 44100, 48000])
def test_continuous_gap_controls_ring_and_respects_gm(rate):
    closed, half, full = [hit(42, sr=rate, hat_openness=o) for o in (0., .5, 1.)]
    np.testing.assert_array_equal(hit(42, sr=rate), closed)
    np.testing.assert_array_equal(hit(46, sr=rate), full)
    np.testing.assert_array_equal(hit(60, sound='open_hat', sr=rate), full)

    def tail(x):
        return np.linalg.norm(x[rate//6:])/np.linalg.norm(x)

    assert tail(closed) < tail(half) < tail(full)
    for x in (closed, half, full, hit(44, sr=rate)):
        assert np.isfinite(x).all() and .01 < abs(x).max() < 1 and x[-1] == 0
    assert not np.array_equal(full, hit(46, seed=28, sr=rate))


def test_plate_color_tuning_decay_and_legacy_drums():
    assert not np.array_equal(hit(46), hit(46, kit=replace(KIT, hat_color=1.)))
    assert not np.array_equal(hit(42), hit(42, tune=-2.))
    np.testing.assert_array_equal(hit(42, decay=1.8, tune=-3.), hit(42, kit=replace(KIT, decay=1.8, tune=-3.)))
    assert len(hit(46, decay=2.)) == 2*len(hit(46))
    for pitch in (36, 38, 45, 49, 51):
        np.testing.assert_array_equal(hit(pitch, sr=8000), hit(pitch, kit=RockKit(), sr=8000))


def test_closure_is_causal_does_not_restore_energy_and_handles_partial_pressure():
    x = np.ones(1000)
    y = damp_plate(x, 1000, 20, 1., [(0, 0.), (120, 1.), (220, .5), (320, 1.), (420, 0.)])
    np.testing.assert_array_equal(y[:201], 1.)
    assert y[400] == pytest.approx(np.exp(-.2*9))
    assert y[500] == pytest.approx(np.exp(-.2*9-.1*36))
    assert np.all(np.diff(y) <= 0.) and np.all(x == 1.)
    assert damp_plate(x, 1000, 0, .8, [(0, .8), (100, 1.)]) is x


@pytest.mark.parametrize('sound,gap', [('open_hat', 1.), ('hat', 0.), ('pedal_hat', 0.), ('kick', 1.)])
def test_pedal_on_track_uses_actual_sound_and_absolute_sample_clock(monkeypatch, sound, gap):
    # A second stick or pedal moves the plates even when intentionally silent.
    monkeypatch.setattr(RockKit, 'voice', lambda self, v, ctx, rng: np.full(ctx.sr, float(v.vel)))
    first = Note(60, .1, 1.).param(sound='open_hat')
    stop = Note(46, .1, 0.).param(sound=sound)
    part = place([(.25, first), (.75, stop)])
    score = Song(Track('kit', KIT)(part), sample_rate=16000, bpm=60, tempo=[(0, 60), (.5, 120)]).compile()
    ctx = RenderContext(16000, 60, offset=4000)
    result = _render_voices(KIT, score.events, score.tempo_map(), ctx, 16000, 'kit', ctx.offset)
    np.testing.assert_array_equal(result[:6001], 1.)
    assert result[7600] == pytest.approx(np.exp(-3.6*(1.-gap)))


def test_pedal_and_gap_round_trip_with_close_at_same_sample():
    s = Song(Track('kit', KIT)(Note(42, .1).param(hat_openness=.55) | Note(44, .1).shift(.11)
                               | Note(46, .1).shift(.11)), sample_rate=22050, bpm=60, loudness=None).compile()
    result = render_score(s).audio
    np.testing.assert_array_equal(result, render_score(Score.from_json(s.to_json())).audio)
    assert np.max(abs(result[:, 17000:]), initial=0.) < 1e-6
    assert len(hit(44, replace(KIT, decay=.01))) <= 44100*replace(KIT, decay=.01).release_time()


@pytest.mark.parametrize('bad', [-1., 1.01, np.inf, np.nan, True, None, '1'])
def test_bad_controls_rejected(bad):
    with pytest.raises(ValueError):
        replace(KIT, hat_color=bad)
    with pytest.raises(ValueError):
        hit(46, hat_openness=bad)


def test_incompatible_controls_rejected():
    with pytest.raises(ValueError):
        hit(46, kit=RockKit(), hat_openness=.2)
    for pitch in (36, 38, 44):
        with pytest.raises(ValueError):
            hit(pitch, hat_openness=.2)
    with pytest.raises(ValueError):
        RockKit(hat_color=1.)
    with pytest.raises(ValueError):
        RockKit(hat_model='unknown')


def test_closure_audit_uses_late_peak_and_finite_plate_metrics():
    audit = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'hi_hat_audit.py'))
    x = np.zeros(44100)
    x[100:550] = 1.
    x[13230:13671] = .7
    assert audit['closure'](x) == pytest.approx(.305)
    case = dict(kit='colomboADK', art='half', velocity=.7, role='fit', n=1)
    control = audit['synth']('half', .7, case['kit'], 'plates', 17, None)
    result = audit['measure'](case, control)
    assert result['plates'][0]['spectrum_db'] == result['plates'][0]['q95_ms'] == 0.
    assert result['legacy'][0]['spectrum_db'] > 0


def test_independent_kit_uses_unfitted_color_and_handles_foot():
    audit = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'hi_hat_audit.py'))
    synth = audit['synth']
    foot = synth('foot', .5, 'salamander', 'neutral', 17, None, opening=0.)
    case = dict(kit='salamander', art='foot', velocity=.5, role='check', n=1, opening=0.)
    result = audit['measure'](case, foot)
    assert 'plates' not in result
    assert result['neutral'][0]['spectrum_db'] == 0.
    for mode in ('legacy', 'timed', 'neutral'):
        low, high = [synth('half', .5, 'salamander', mode, 17, None, opening=g) for g in (.125, .875)]
        assert np.linalg.norm(low[10000:]) < np.linalg.norm(high[10000:])


@pytest.mark.parametrize('rate', [8000, 22050, 44100, 48000])
def test_slow_free_plate_modes_and_foot_release(rate):
    kit = replace(KIT, hat_model='long_ring')
    y = hit(46, kit, sr=rate)
    assert 8*rate < len(y) <= kit.release_time()*rate and np.isfinite(y).all()
    assert np.linalg.norm(y[rate:2*rate])/np.linalg.norm(y) > .05
    energy = np.cumsum(y*y)
    assert 1.4 < np.searchsorted(energy, .95*energy[-1])/rate < 2.2
    assert len(hit(46, kit, sr=rate, decay=1.5)) <= rate*kit.release_time_for({'decay': 1.5})
    assert len(hit(44, kit, sr=rate)) == round(.38*rate)
    np.testing.assert_array_equal(hit(42, kit, sr=rate, hat_openness=1.), y)


def test_long_ring_is_continuous_across_nearby_gaps_and_can_be_choked():
    kit = replace(KIT, hat_model='long_ring')
    a = hit(46, kit, sr=16000, hat_openness=.75)
    b = hit(46, kit, sr=16000, hat_openness=.75001)
    assert np.linalg.norm(a-b[:len(a)])/np.linalg.norm(a) < .001
    part = Note(46, .05).param(hat_openness=.9) | Note(44, .1).shift(.4)
    score = Song(Track('kit', kit)(part), sample_rate=16000, bpm=60, loudness=None).compile()
    y = render_score(score).audio
    assert y.shape[1] < 16000
    np.testing.assert_array_equal(y, render_score(Score.from_json(score.to_json())).audio)


def test_diffuse_tail_reduces_line_concentration_and_leaves_closed_hits_alone():
    dry = replace(KIT, hat_model='long_ring')
    diffuse = replace(dry, hat_diffusion=1.)
    np.testing.assert_array_equal(hit(42, dry), hit(42, diffuse))
    np.testing.assert_array_equal(hit(44, dry), hit(44, diffuse))

    def concentration(kit):
        x = hit(46, kit, sr=22050, hat_openness=.75)[22050:33075]
        power = abs(np.fft.rfft(x*np.hanning(len(x))))**2
        return np.sort(power)[-32:].sum()/power.sum()

    assert concentration(diffuse) < .6*concentration(dry)
    for model, value in [('legacy', .2), ('plates', .2), ('long_ring', -1.), ('long_ring', np.nan)]:
        with pytest.raises(ValueError, match='hat_diffusion'):
            replace(KIT, hat_model=model, hat_diffusion=value)
