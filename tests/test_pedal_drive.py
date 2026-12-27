import hashlib
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import Cabinet, ElectricGuitar, GuitarAmp, Note, PedalDrive, Song, Track
from notes.engine import RenderContext, build_effect, build_instrument, render_score, write_wav
from notes.engine.effects.pedal import _integrated
from notes.engine.mixer import _render_track, _render_voices
from notes.ir import Score


@pytest.mark.parametrize('rate', [8000, 22050, 44100, 48000, 96000])
def test_silence_channel_independence_and_odd_lengths(rate):
    effect = PedalDrive(bias=.55, gain_db=53.)
    ctx = RenderContext(rate, 90)
    left = np.random.default_rng(42).normal(size=3017)
    x = np.stack([left, left*0])
    before = x.copy()
    y = effect.process(x, ctx)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(y[0], effect.process(x[:1], ctx)[0])
    np.testing.assert_array_equal(y[1], np.zeros_like(left))
    assert y.shape == x.shape and np.isfinite(y).all()
    assert effect.process(x[:, :0], ctx).shape == (2, 0)
    assert effect.process(x[:, :1], ctx).shape == (2, 1)


def test_gain_structure_and_dc_rejection():
    ctx = RenderContext(48000, 60)
    t = np.arange(ctx.sr)/ctx.sr
    x = .18*np.sin(2*np.pi*377*t)[None]
    effect = PedalDrive(direct=0., bias=0., compression=1.)
    y = effect.process(x, ctx)
    np.testing.assert_allclose(replace(effect, trim_db=-14.).process(x, ctx), y*10**(.3), atol=1e-12)
    np.testing.assert_allclose(effect.process(-x, ctx), -y, atol=1e-12)
    assert not np.allclose(replace(effect, gain_db=48.).process(x, ctx), y)
    assert not np.allclose(replace(effect, bias=.3).process(-x, ctx), -y)
    dc = effect.process(np.ones_like(x), ctx)
    assert np.max(abs(dc[:, ctx.sr//2:-100])) < 1e-8


def test_clipper_antialiasing_removes_folded_fifth():
    sr = 48000
    t = np.arange(sr)/sr
    x = np.sin(2*np.pi*5300*t)
    stage = PedalDrive(compression=1., gain_db=36., bias=0.)
    # 5 * 5300Hz folds to 21.5 kHz at base rate.
    powers = [abs(np.fft.rfft(stage._clip(x, factor)*np.hanning(sr)))[21500] for factor in (1, 4)]
    assert powers[1] < .15*powers[0]


def test_stage_is_after_combined_pickup_and_before_cabinet():
    effect = PedalDrive(gain_db=39., compression=.67)
    inst = ElectricGuitar(drive_stage=effect, damp_replucks=True)
    part = (Note(40, .65).param(string=6) | Note(47, .63).param(string=5).shift(.02)).shift(.25)
    score = Song(Track('power', inst)(part), sample_rate=44100, bpm=60, seed=17, loudness=None).compile()
    offset, result, _ = _render_track(score, 'power')
    ctx = RenderContext(44100, 60, seed=17, offset=offset)
    pickup, drive, cab = inst.inserts()
    assert drive is effect and isinstance(cab, Cabinet)
    assert replace(inst, amplified=False).inserts() == (pickup,)
    assert isinstance(replace(inst, drive_stage=None).inserts()[1], GuitarAmp)
    x = _render_voices(inst, score.events, score.tempo_map(), ctx, result.shape[1], 'power', offset)
    expected = cab.process(effect.process(pickup.process(x[None], ctx), ctx), ctx)
    np.testing.assert_allclose(result[0], expected[0]/np.sqrt(2.), atol=1e-7)
    np.testing.assert_array_equal(result, _render_track(Score.from_json(score.to_json()), 'power')[1])
    assert inst == build_instrument(inst.to_spec())
    assert effect == build_effect(effect.to_spec())
    old = score.to_dict()
    old['tracks'][0]['instrument'].pop('drive_stage')
    assert not np.array_equal(render_score(score).audio, render_score(Score.from_dict(old)).audio)


@pytest.mark.parametrize('kwargs', [dict(compression=True), dict(gain_db=np.nan), dict(direct=-.01),
                                     dict(tight_hz=0), dict(cutoff_hz=np.inf), dict(presence_db=22), dict(bias=None)])
def test_bad_controls_rejected(kwargs):
    with pytest.raises(ValueError):
        PedalDrive(**kwargs)
    with pytest.raises(ValueError, match='drive_stage'):
        ElectricGuitar(drive_stage=GuitarAmp().to_spec())


def test_pedal_fit_preserves_relative_levels_and_prevents_reuse(tmp_path):
    tools = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'pedal_audit.py'))
    x = np.random.default_rng(42).standard_normal(5*tools['SR'])
    data = tools['segments'](x)[None]
    ref = tools['descriptor'](data)
    np.testing.assert_allclose(tools['descriptor'](.04*data), ref, atol=1e-10)
    data[:, -1] *= .1
    modified = tools['descriptor'](data)
    assert modified[0, -1, -1]-ref[0, -1, -1] == pytest.approx(-45.)
    with pytest.raises(ValueError, match='training'):
        tools['evaluate']([{'Clean': {'sha256': 'seen'}}],
                          {'effect': 'RAT', 'wet_hashes': [], 'dry_hashes': ['seen']}, tmp_path/'scores.json')


def test_pedal_reference_duration_covers_analysis_without_warping(tmp_path):
    tools = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'pedal_audit.py'))
    path = tmp_path/'clip.wav'
    for count in (238253, 240297, 120000):
        x = np.zeros(count)
        x[173] = .7
        write_wav(path, x, 48000, bits=24)
        entry = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if count < 3*48000:
            with pytest.raises(ValueError):
                tools['audio'](entry)
        else:
            y = tools['audio'](entry)
            assert len(y) == count and np.argmax(y) == 173


@pytest.mark.parametrize('mix', [0., .6, 1.])
def test_centered_clipper_integral_matches_quadrature_at_turns_and_on_plateaus(mix):
    from scipy.integrate import quad

    z = np.array([0., .01, -.4, 800., -300., .55, .55, .55+1e-8, .91, -999.])
    output = _integrated(z, mix)

    def average(a, b):
        def f(t):
            x = a*(1.-t)+b*t
            return mix*np.tanh(x)+(1.-mix)*np.arcsinh(x)
        return quad(f, 0., .5, epsabs=1e-11, epsrel=1e-11)[0]

    padded = np.pad(z, 1, mode='edge')
    expected = [average(v, padded[i])+average(v, padded[i+2]) for i, v in enumerate(z)]
    np.testing.assert_allclose(output, expected, atol=1e-9, rtol=1e-9)


def test_integrated_drive_blocks_silence_and_channels():
    x = np.random.default_rng(42).normal(size=(2, 131081))
    x[1] = 0.
    y = _integrated(x, .8)
    np.testing.assert_allclose(y[0, 65533:65542], _integrated(x[0, 65532:65543], .8)[1:-1], atol=1e-12)
    effect = PedalDrive(gain_db=75., bias=.59, integrated=True)
    out = effect.process(x, RenderContext(48000, 60))
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(out[1], 0.)
    assert build_effect(effect.to_spec()) == effect
    with pytest.raises(ValueError):
        replace(effect, integrated=1)


def test_integration_improves_high_gain_guitar_against_high_rate_control():
    t = np.arange(24000)/48000
    x = .4*np.sin(2*np.pi*330*t)+.26*np.sin(2*np.pi*991*t)+.11*np.sin(2*np.pi*2320*t)
    effect = PedalDrive(gain_db=74., bias=.59, compression=1.)
    gold = effect._clip(x, 64)
    rms = lambda y: np.linalg.norm((y-gold)[500:-500])  # noqa: E731
    assert rms(replace(effect, integrated=True)._clip(x)) < .4*rms(effect._clip(x))


@pytest.mark.parametrize('name', ['overdrive', 'crunch', 'distortion'])
def test_preset_gain_and_tracking(name):
    stage = PedalDrive.preset(name)
    assert stage.integrated and stage == build_effect(stage.to_spec())
    assert PedalDrive.preset(name, gain_db=28.) == replace(stage, gain_db=28.)
    x = np.random.default_rng(42).standard_normal((2, 17041))
    ctx = RenderContext(44100, 60)
    np.testing.assert_array_equal(stage.process(x, ctx), stage._process(x, ctx, factor=4))
    with pytest.raises(ValueError):
        PedalDrive.preset('unknown')
