import json

import numpy as np
import pytest
from notes import Cabinet, ElectricGuitar, PedalDrive, Score, SingleCoilGuitar, Song, Track, strum
from notes.engine import RenderContext, build_effect, build_instrument, render_score


@pytest.mark.parametrize('drive', [.3, .5, 1.])
def test_filter_brightness_and_no_jump(drive):
    ctx = RenderContext(48000, 60)
    x = .05*np.sin(2*np.pi*220*np.arange(16000)/ctx.sr)
    def spectrum(tone):
        y = PedalDrive.rodent(drive, tone).process(x, ctx)[4000:]
        p = abs(np.fft.rfft(y*np.hanning(len(y))))**2
        return 10*np.log10(p[625:1500].sum()/p[:625].sum())
    levels = np.array([spectrum(tone) for tone in np.linspace(0., 1., 21)])
    assert np.all(np.diff(levels) < 0.)
    assert levels[0]-levels[-1] > 8.
    assert abs(spectrum(.50001)-spectrum(.49999)) < .01


@pytest.mark.parametrize('sr', [8000, 22050, 44100, 48000, 96000])
def test_rodent_at_different_rates(sr):
    ctx = RenderContext(sr, 60.)
    t = np.arange(sr//4)/sr
    x = np.stack([.09*np.cos(2*np.pi*110*t), np.zeros_like(t)])
    for drive in [.3, .5, 1.]:
        for tone in (0., .5, 1.):
            fx = PedalDrive.rodent(distortion=drive, filter_position=tone)
            assert build_effect(json.loads(json.dumps(fx.to_spec()))) == fx
            y = fx.process(x, ctx)
            assert y.shape == x.shape and np.isfinite(y).all()
            assert np.std(y[0]) > .01 and np.max(abs(y[1])) < 1e-12
            assert np.max(abs(y[0])) < 1.


def test_control_changes_harmonics_at_equal_input_level():
    ctx = RenderContext(48000, 60.)
    t = np.arange(ctx.sr)/ctx.sr
    x = .05*np.sin(2*np.pi*220*t)
    ratios = []
    for drive in [.3, .5, 1.]:
        fx = PedalDrive.rodent(distortion=drive)
        y = fx.process(x, ctx)[ctx.sr//2:]
        p = abs(np.fft.rfft(y*np.hanning(len(y))))
        ratios.append(np.linalg.norm(p[1250:3000])/p[110])
    assert ratios[0] < ratios[1] < ratios[2]


@pytest.mark.parametrize('name,x', [('distortion', .29), ('distortion', True), ('distortion', 1.001),
                                    ('distortion', '1'), ('filter_position', -1.), ('filter_position', np.nan),
                                    ('filter_position', 1.01), ('filter_position', False)])
def test_bad_controls(name, x):
    with pytest.raises(ValueError):
        PedalDrive.rodent(**{name: x})


@pytest.mark.parametrize('factory', [ElectricGuitar, SingleCoilGuitar.flatwound])
def test_pedal_on_summed_guitar(factory):
    pedal = PedalDrive.rodent(.71, .58)
    g = factory(drive_stage=pedal)
    assert g.inserts()[-2] == pedal
    assert isinstance(g.inserts()[-1], Cabinet)
    assert build_instrument(g.to_spec()) == g
    s = Song(Track('test', g)(strum((None, 0, 2, 2, None, None), .6, vel=.68)), sample_rate=24000).compile()
    y = render_score(s).audio
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)
    assert np.std(y) > .005
