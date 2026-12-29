import json
from dataclasses import replace

import numpy as np
import pytest
from notes import Piano
from notes.ears import GrandStrike, fit_grand_colour, grand_bands, voice_grand_colour
from notes.engine import RenderContext, Voice, build_instrument
from notes.engine.grand import colour_offsets


def test_grand_bands_ignore_gain_onset_and_channel_polarity():
    sr = 44100
    t = np.arange(sr)/sr
    x = sum(np.sin(2*np.pi*f*t)*a for f, a in [(300, 1.), (1500, .1), (3000, .01), (6000, .001)])
    mono = grand_bands(x, sr)
    stereo = grand_bands(np.pad(np.array([x, -x])*.033, ((0, 0), (4410, 0))), sr)
    np.testing.assert_allclose(mono, stereo, atol=.1)
    np.testing.assert_allclose(mono, [-20., -40., -60.], atol=.1)
    for bad in (x[:100], x*0, x*np.nan, np.tile(x, (3, 1)), np.r_[x[:5000], np.zeros(sr)]):
        with pytest.raises(ValueError):
            grand_bands(bad, sr)


def test_recalibration_replaces_previous_profile():
    source = Piano.grand(register_model="balanced", ring_method="blocks", felt_colour=1.)
    ctx = RenderContext(48000, 100.)
    strikes = []
    for k in (54, 60, 67):
        v = Voice(440*2**((k-69)/12), k, 1.1, .6, {})
        y = source.voice(v, ctx, np.random.default_rng(42))
        strikes.append(GrandStrike(y, 48000, k, .6))
    changed = replace(source, colour_profile=((2., 2., 2.),)*30)
    result = voice_grand_colour(changed, iter(strikes))
    np.testing.assert_allclose(result.colour_profile, 0., atol=1.e-6)
    assert replace(result, colour_profile=()) == source
    with pytest.raises(ValueError):
        voice_grand_colour(source, [replace(strikes[0], velocity=0.)])


def test_fit_and_restore():
    keys = [45, 51, 57, 63]*2
    velocities = [.12]*4 + [.85]*4
    rendered = np.full((8, 3), -24.)
    target = rendered.copy()
    target[:4, 1] -= 8.
    target[4:, 1] += 5.
    profile = fit_grand_colour(keys, velocities, target, rendered)
    assert np.shape(profile) == (30, 3)
    assert colour_offsets(profile, 54, .12)[1] < -3.
    assert colour_offsets(profile, 54, .85)[1] > 1.
    assert not any(colour_offsets(profile, 75, .85))
    piano = Piano.grand(register_model="balanced")
    assert "colour_profile" not in piano.to_spec()
    tuned = replace(piano, colour_profile=profile)
    assert build_instrument(json.loads(json.dumps(tuned.to_spec()))) == tuned

    def play(instrument, key):
        v = Voice(440*2**((key-69)/12), key, .24, .12, {})
        return instrument.voice(v, RenderContext(24000, 60), np.random.default_rng(42))

    assert not np.array_equal(play(piano, 54), play(tuned, 54))
    np.testing.assert_array_equal(play(piano, 75), play(tuned, 75))
    for bad in (profile[:-1], [(np.nan, 0., 0.)]*30, [(11., 0., 0.)]*30):
        with pytest.raises(ValueError):
            replace(piano, colour_profile=bad)
    with pytest.raises(ValueError):
        Piano(colour_profile=profile)
    with pytest.raises(ValueError):
        fit_grand_colour([51]*8, velocities, target, rendered)
    with pytest.raises(ValueError):
        fit_grand_colour(keys, velocities, target, rendered[:, :2])
