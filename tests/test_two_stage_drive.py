from dataclasses import replace

import numpy as np
import pytest
from notes import ElectricGuitar, Note, SingleCoilGuitar, Song, Track, TwoStageDrive
from notes.engine import RenderContext, build_effect, build_instrument, render_score
from notes.ir import Score

MODELS = [TwoStageDrive.rodent(v) for v in ("mild", "normal", "hard")] + [
    TwoStageDrive.drop_kick(v) for v in ("normal", "soft", "tense")
]


def test_output_saturation_precedes_trim_and_keeps_filter_memory():
    ctx = RenderContext(24000, 100.)
    x = np.random.default_rng(42).normal(0., .14, (2, 12901))
    stage = TwoStageDrive.rodent()
    tuned = replace(stage, output_stage=1.)
    assert 'output_stage' not in stage.to_spec()
    assert build_effect(tuned.to_spec()) == tuned
    assert tuned.tail(ctx) >= .36
    a, b = stage.process(x, ctx), tuned.process(x, ctx)
    assert not np.array_equal(a, b)
    np.testing.assert_allclose(tuned._process(x, ctx, factor=4, block=933), b, atol=1e-10)
    np.testing.assert_allclose(replace(tuned, trim_db=tuned.trim_db-6.).process(x, ctx),
                               b*10**(-6./20.), atol=1e-10)
    np.testing.assert_allclose(replace(tuned, output_stage=.5).process(x, ctx), .5*(a+b), atol=1e-10)
    np.testing.assert_array_equal(tuned.process(0.*x, ctx), 0.*x)


def test_low_relief_wraps_both_stages_and_preserves_legacy_spec():
    from notes.engine.dsp import filt

    ctx = RenderContext(24000, 100.)
    dry = np.random.default_rng(42).normal(0., .04, (2, 12817))
    stage = TwoStageDrive.rodent(dynamics=.65)
    assert "low_relief" not in stage.to_spec()
    tuned = replace(stage, low_relief=.75)
    assert build_effect(tuned.to_spec()) == tuned
    cut = filt(dry, "lowshelf", 390., ctx.sr, gain_db=-12.)
    expected = filt(stage.process(cut, ctx), "lowshelf", 390., ctx.sr, gain_db=12.)
    np.testing.assert_allclose(tuned._process(dry, ctx, factor=4, block=756), expected, atol=1e-10)
    for bad in (True, -.1, 1.01, np.nan):
        with pytest.raises(ValueError, match="low_relief"):
            replace(stage, low_relief=bad)


def test_tail_dynamics_releases_on_new_pick_without_boosting_or_changing_pan():
    sr = 16000
    ctx = RenderContext(sr, 100.)
    t = np.arange(sr)/sr
    note = .18*np.sin(440.*np.pi*t)*np.exp(-3.*t)
    line = np.r_[note, .32*note]
    dry = np.stack((line, .6*line))
    stage = TwoStageDrive.rodent()
    tuned = replace(stage, tail_dynamics=1.)
    assert 'tail_dynamics' not in stage.to_spec()
    assert build_effect(tuned.to_spec()) == tuned
    for bad in (-.1, np.nan, True, 1.1):
        with pytest.raises(ValueError, match='tail_dynamics'):
            replace(stage, tail_dynamics=bad)
    x, y = [m.process(dry, ctx) for m in (stage, tuned)]
    assert np.all(abs(y) <= abs(x))
    np.testing.assert_allclose(x[0]*y[1], x[1]*y[0], atol=1.e-12)
    for start in [0, sr]:
        onset = slice(start+400, start+1200)
        end = slice(start+12000, start+14000)
        assert np.std(y[:, onset]) > .9*np.std(x[:, onset])
        assert np.std(y[:, end]) < .6*np.std(x[:, end])
    np.testing.assert_array_equal(tuned.process(np.zeros((2, 32)), ctx), 0.)


def test_drive_dynamics_matches_decay_and_preserves_stereo():
    sr = 24000
    ctx = RenderContext(sr, 100.)
    t = np.arange(sr)/sr
    note = .15*np.exp(-2.*t)*np.sin(2*np.pi*220*t)
    dry = np.stack((note, note*.65))
    pedal = TwoStageDrive.rodent()
    tuned = replace(pedal, dynamics=.8)
    assert "dynamics" not in pedal.to_spec()
    assert build_effect(tuned.to_spec()) == tuned
    a, b = [m.process(dry, ctx) for m in (pedal, tuned)]
    np.testing.assert_allclose(a[0]*b[1], a[1]*b[0], atol=1.e-12)
    np.testing.assert_allclose(tuned._process(dry, ctx, factor=4, block=1679), b, atol=1.e-9)

    def decay(x):
        return 20*np.log10(np.linalg.norm(x[:, 18000:21000])/np.linalg.norm(x[:, 2000:5000]))

    assert abs(decay(b)-decay(dry)) < abs(decay(a)-decay(dry))
    assert abs(b).max() <= abs(a).max()*10**(3./20.)
    for n in (0, 1, 21, 10000):
        x = np.zeros(n)
        np.testing.assert_array_equal(tuned.process(x, ctx), x)
    for bad in (-1., True, np.nan, 1.1):
        with pytest.raises(ValueError, match="dynamics"):
            replace(pedal, dynamics=bad)


def test_static_drive_calibration_keeps_rests_pan_and_dynamics():
    m = TwoStageDrive.rodent(input_db=-35.)
    assert "bias_tracking" not in m.to_spec()
    x = np.repeat([0., .01, .1, .2, .1, 0.], 4800)
    for dry in (x, np.stack((x, .1*x)), np.r_[np.zeros(48000), x]):
        assert m.match_input(dry, 48000).input_db == pytest.approx(.5)
    assert m.match_input(x*.001, 48000).input_db == 24.
    for bad in ([], np.zeros(3), [np.nan], np.ones((1, 1, 2))):
        with pytest.raises(ValueError):
            m.match_input(bad, 48000)
    for value in (True, 2.1, np.inf):
        with pytest.raises(ValueError):
            replace(m, bias_tracking=value)
    t = np.arange(24000)/48000
    wave = .1*np.sin(2*np.pi*220*t)
    drive = TwoStageDrive.rodent()
    tracked = replace(drive, bias_tracking=-1.5)
    ctx = RenderContext(48000, 90)
    assert np.std(drive.process(wave, ctx)-tracked.process(wave, ctx)) > .001


@pytest.mark.parametrize("drive", [*MODELS, TwoStageDrive.rodent(filter_position=0.),
                                   TwoStageDrive.rodent(filter_position=.83),
                                   TwoStageDrive.rodent(second_bias=-.6, bias_tracking=-1.5)])
def test_independent_channels_and_exact_block_boundaries(drive):
    ctx = RenderContext(48000, 95.0)
    rng = np.random.default_rng(42)
    x = rng.normal(size=32771) * 0.016
    u = np.stack([x, np.zeros_like(x)])
    y = drive.process(u, ctx)
    assert np.isfinite(y).all() and np.max(abs(y[0])) > 0.01
    assert not np.any(y[1])
    np.testing.assert_array_equal(y[0], drive.process(x, ctx))
    for block in (113, 65536):
        np.testing.assert_array_equal(y, drive._process(u, ctx, factor=4, block=block))
    assert drive.process(u[:, :0], ctx).shape == (2, 0)
    assert drive.process(u[:, :1], ctx).shape == (2, 1)
    assert np.isfinite(drive.process(u[:, :1], ctx)).all()
    assert drive == build_effect(drive.to_spec())


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 44100, 48000, 96000])
def test_rodent_filter_matches_hardware_tilt(rate):
    ctx = RenderContext(rate, 90)
    x = np.random.default_rng(128).normal(size=rate, scale=.03)
    band = np.fft.rfftfreq(rate, 1/rate)
    def levels(position):
        y = TwoStageDrive.rodent(filter_position=position).process(x, ctx)
        p = abs(np.fft.rfft(y*np.hanning(rate)))**2
        return 10*np.log10([p[abs(band-hz)<40].sum() for hz in [100, 1000, 3000]])
    values = np.array([levels(t) for t in (0., .25, .5, .75, 1.)])
    assert np.all(np.diff(values, axis=0) < 0.)
    np.testing.assert_allclose(values[0]-values[2], [.15, .55, 2.5], atol=.5)
    np.testing.assert_allclose(values[4]-values[2], [-.75, -5.54, -11.72], atol=.65)
    assert "filter_position" not in TwoStageDrive.rodent().to_spec()


@pytest.mark.parametrize("sr", [8000, 16000, 22050, 44100, 48000, 96000])
def test_sweep_silence_gain_and_dc(sr):
    ctx = RenderContext(sr, 90.0)
    t = np.arange(sr) / sr
    x = 0.036 * np.sin(2 * np.pi * (95.0 * t + 0.37 * sr * t * t))
    drive = TwoStageDrive.drop_kick("soft")
    y = drive.process(x, ctx)
    assert abs(y).max() < 2.0
    np.testing.assert_array_equal(-y, replace(drive, polarity=1).process(x, ctx))
    np.testing.assert_allclose(
        y * 0.5, replace(drive, trim_db=drive.trim_db + 20 * np.log10(0.5)).process(x, ctx), atol=2.0e-12
    )
    z = replace(drive, input_db=-20.0).process(x, ctx)
    assert np.std(y - z * 10.0) > 0.2
    steady = drive.process(np.full(sr, 0.2), ctx)
    assert np.max(abs(steady[sr * 3 // 4 : -32])) < 2.0e-6
    assert not np.any(drive.process(np.zeros(76), ctx))


@pytest.mark.parametrize("drive", MODELS)
def test_high_gain_convergence_on_decay(drive):
    ctx = RenderContext(48000, 123.0)
    t = np.arange(12800) / ctx.sr
    x = 0.12 * (np.sin(2 * np.pi * 330 * t) + 0.18 * np.sin(2 * np.pi * 993 * t)) * np.exp(-5 * t)
    a = drive.process(x, ctx)
    b = drive._process(x, ctx, factor=16)
    assert 20.0 * np.log10(np.std((a - b)[32:-32]) / np.std(b)) < -39.0


@pytest.mark.parametrize("factory", [ElectricGuitar, SingleCoilGuitar.wide_pick])
def test_nested_inserts_share_the_same_pedal_and_score_survives_ir(factory):
    effect = TwoStageDrive.drop_kick("tense", input_db=-18.0)
    src = factory(drive_stage=effect)
    assert build_instrument(src.to_spec()) == src
    assert effect in src.inserts()
    score = Song(
        Track("part", src)(Note(52, 0.4, 0.7).param(string=4) | Note(59, 0.35, 0.5).param(string=3).shift(0.015)),
        bpm=95,
        sample_rate=22050,
        loudness=None,
    ).compile()
    a = render_score(score, workers=1)
    b = render_score(Score.from_json(score.to_json()), workers=1)
    np.testing.assert_array_equal(a.audio, b.audio)
    assert np.std(a.audio) > 1.0e-6


@pytest.mark.parametrize(
    "key,bad",
    [
        ("input_hz", None),
        ("filter_position", True),
        ("filter_position", -0.01),
        ("filter_position", 1.1),
        ("filter_position", np.nan),
        ("output_stage", np.nan),
        ("output_stage", True),
        ("output_stage", 1.1),
        ("first_gain_db", True),
        ("coupling", np.inf),
        ("parallel", -1.0),
        ("polarity", False),
        ("polarity", 0),
        ("first_bias", np.nan),
        ("trim_db", 29.0),
    ],
)
def test_validation(key, bad):
    with pytest.raises(ValueError, match=key):
        TwoStageDrive(**{key: bad})


def test_mode_validation_and_factory_defaults():
    assert TwoStageDrive.rodent() == TwoStageDrive()
    assert len(set(MODELS)) == 6
    with pytest.raises(ValueError, match="mode"):
        TwoStageDrive.rodent("soft")
    with pytest.raises(ValueError, match="mode"):
        TwoStageDrive.drop_kick("turbo")
