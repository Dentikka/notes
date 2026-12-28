import json
from dataclasses import replace

import numpy as np
import pytest
from notes import Cabinet, ElectricGuitar, PedalDrive, Score, SingleCoilGuitar, Song, Track, strum
from notes.engine import RenderContext, Voice, build_effect, build_instrument, render_score
from notes.engine.effects.combo import combo_ir, response
from notes.engine.flatwound import flatwound_load

MODELS = ['combo', 'practice', 'stack', 'stack_mic', 'stack_ribbon']


@pytest.mark.parametrize('rate', [8000, 16000, 22050, 24000, 44100, 48000, 96000])
@pytest.mark.parametrize('model', MODELS)
def test_magnitude_phase_and_tail(rate, model):
    c = Cabinet(model=model, room=0.)
    assert build_effect(c.to_spec()) == c
    ctx = RenderContext(rate, 90)
    ir = combo_ir(rate, .5, 0., practice=model=='practice', stack=model.startswith('stack'),
                  mic_phase=model in ('stack_mic', 'stack_ribbon'), ribbon=model=='stack_ribbon')
    assert len(ir) == ctx.samples(c.tail(ctx))
    assert not ir.flags.writeable and abs(ir.sum()) < .002
    signal = np.zeros((2, rate))
    signal[0, 0] = 1.
    y = c.process(signal, ctx)
    np.testing.assert_allclose(y[0, :len(ir)], ir, atol=1e-12)
    np.testing.assert_allclose(y[0, len(ir):], 0., atol=1e-12)
    assert not y[1].any() and np.count_nonzero(signal) == 1
    hz = np.arange(80, min(9000, int(.45*rate)))
    actual = abs(np.fft.rfft(y[0]))[hz]
    expected = response(hz, .5, practice=model=='practice', stack=model.startswith('stack'),
                        ribbon=model=='stack_ribbon')
    assert np.max(abs(20*np.log10(actual/expected))) < .04


@pytest.mark.parametrize('rate', [8000, 44100, 48000, 96000])
def test_stack_mic_rotates_bass_and_delays_treble(rate):
    a = combo_ir(rate, .5, 0., stack=True)
    b = combo_ir(rate, .5, 0., stack=True, mic_phase=True)
    assert not np.any(b[:round(.00042874*rate)-1])
    bins = [77, 1000]
    ratio = np.fft.rfft(b, rate)[bins] / np.fft.rfft(a, rate)[bins]
    np.testing.assert_allclose(abs(ratio), 1., atol=1e-4)
    residual = ratio * np.exp(2j*np.pi*np.array(bins)*.00042874)
    assert residual[0].real < -.99
    assert .14 < np.angle(residual[1]) < .28


@pytest.mark.parametrize('rate', [8000, 24000, 44100, 48000, 96000])
def test_ribbon_path_and_polarity(rate):
    a = combo_ir(rate, .5, 0., stack=True, ribbon=True)
    b = combo_ir(rate, .5, 0., stack=True, ribbon=True, mic_phase=True)
    assert not np.any(b[:round(.00100674*rate)-1])
    bins = np.array([77, 550])
    ratio = np.fft.rfft(b, rate)[bins] / np.fft.rfft(a, rate)[bins]
    np.testing.assert_allclose(abs(ratio), 1., atol=1e-4)
    residual = ratio*np.exp(2j*np.pi*bins*.00100674)
    assert residual[0].real < -.99 and residual[1].real > .8
    with pytest.raises(ValueError, match="ribbon"):
        combo_ir(rate, .5, 0., ribbon=True)


@pytest.mark.parametrize('model', MODELS)
def test_combo_controls(model):
    air = np.array([180., 3300., 5000., 14000.])
    dull, flat, bright = (response(air, t, practice=model=='practice', stack=model.startswith('stack'),
                                   ribbon=model=='stack_ribbon')
                          for t in [0., .5, 1.])
    assert abs(bright[0]-dull[0]) < .02
    assert np.all(bright[1:3] > flat[1:3]) and np.all(flat[1:3] > dull[1:3])
    assert flat[3] < .05
    x = np.random.default_rng(42).normal(size=(2, 2017))
    c = Cabinet(model=model)
    ctx = RenderContext(44100, 96)
    y = c.process(x, ctx)
    assert not np.array_equal(y, replace(c, room=0.).process(x, ctx))
    assert np.isfinite(y).all() and c.process(x[:, :0], ctx).size == 0
    np.testing.assert_allclose(c.process(.25*x, ctx), y*.25, atol=1e-12)


@pytest.mark.parametrize('key,val', [('tone', True), ('tone', float('nan')), ('tone', 1.1),
                                     ('room', -1.), ('room', float('inf'))])
@pytest.mark.parametrize('model', MODELS)
def test_invalid_combo(key, val, model):
    with pytest.raises(ValueError):
        Cabinet(model=model, **{key: val})


def test_flatwound_damps_upper_partials_by_string():
    rate = 48000
    t = np.arange(rate)/rate
    x = np.sin(2*np.pi*220*t)+np.sin(2*np.pi*3500*t)
    ratios = []
    for i in range(6):
        result = flatwound_load(x, i, rate)
        spectrum = abs(np.fft.rfft(result[rate//2:]))
        ratios.append(spectrum[1750]/spectrum[110])
    assert max(ratios) < .20
    assert ratios[0] > 4*ratios[3] and min(ratios) > .001


@pytest.mark.parametrize('mute', [False, True])
def test_fretting_mutes_and_legacy(mute):
    g = SingleCoilGuitar.flatwound(amplified=False)
    assert build_instrument(json.loads(json.dumps(g.to_spec()))) == g
    old = replace(g, voicing='standard')
    assert 'voicing' not in old.to_spec()
    assert len(g.inserts()) == 1
    ctx = RenderContext(24000, 60)
    for i, pitch in enumerate((64, 59, 55, 50, 45, 40)):
        v = Voice(440*2**((pitch-69)/12), pitch, .18, .77, {'string': i+1, 'palm_mute': mute})
        a, b = [m.voice(v, ctx, np.random.default_rng(73)) for m in (old, g)]
        assert len(a) == len(b) and np.isfinite(b).all()
        assert 0 < np.std(b) < np.std(a)
        assert not g.voice(replace(v, vel=0.), ctx, np.random.default_rng(73)).any()
    with pytest.raises(ValueError):
        replace(g, pickup='neck')
    with pytest.raises(ValueError):
        replace(g, voicing='unknown')


@pytest.mark.parametrize('inst', [SingleCoilGuitar, ElectricGuitar])
def test_summed_drive_and_score_replay(inst):
    g = inst(cabinet='combo', drive_stage=PedalDrive.preset('crunch'))
    if inst is SingleCoilGuitar:
        g = SingleCoilGuitar.flatwound(drive_stage=g.drive_stage)
    assert g.inserts()[-2:] == (g.drive_stage, Cabinet(model='combo'))
    phrase = strum((0, 2, 2, None, None, None), .5, spread=.02)
    s = Song(Track('guitar', g)(phrase), sample_rate=24000, seed=390).compile()
    y = render_score(s).audio
    assert np.std(y) > .005 and np.isfinite(y).all()
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)
