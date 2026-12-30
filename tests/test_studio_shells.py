"""Studio kick and toms. Every test runs without recordings or models."""

from dataclasses import replace

import numpy as np
import pytest
from notes import DrumKit, Note, RockKit, Score, Song, Track, hit, place
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.shells import PITCH, SHELLS
from notes.ir.gm import GM_DRUMS
from notes.performance import read_midi_performance

STUDIO = RockKit(shell_model="studio")


def stroke(name, *, kit=STUDIO, sr=24000, vel=0.7, seed=423, **params):
    v = Voice(0.0, GM_DRUMS[name], 0.08, vel, params)
    return kit.voice(v, RenderContext(sr, 105.0), np.random.default_rng(seed))


CONTACTS = [("kick", "kick_rebound"), ("tom_floor", "floor_contact"), ("tom_floor", "floor_strike"),
            ("tom_floor", "floor_rebound"), ("tom_floor", "floor_ring"), ("tom_floor", "floor_impact")]


def test_floor_impact_delays_the_loud_peak_and_preserves_ring_shape():
    kit = RockKit.acoustic(floor_contact=1., floor_strike=1., floor_rebound=1., floor_ring=1.)
    peaks = []
    for vel in (.28, .9):
        hits = [stroke("tom_floor", kit=kit, vel=vel, seed=i, floor_impact=1.) for i in range(6)]
        peaks.append(np.median([np.argmax(np.abs(y[:2400])) for y in hits]))
        original = stroke("tom_floor", kit=kit, vel=vel, seed=0)
        np.testing.assert_allclose(hits[0][2400:], original[2400:], rtol=1e-10, atol=1e-12)
    assert peaks[1] > peaks[0] + 24


@pytest.mark.parametrize("decay", [.5, 1., 1.4])
def test_floor_ring_preserves_contact_and_sustains_upper_modes(decay):
    kit = RockKit.acoustic(decay=decay, floor_rebound=1., floor_contact=1., floor_strike=1.)
    a, b = [stroke("tom_floor", kit=kit, vel=.36, floor_ring=x) for x in (0., 1.)]
    np.testing.assert_array_equal(a[:int(2400*decay)], b[:int(2400*decay)])

    def upper(y):
        x = y[round(24000*decay):round(48000*decay)]
        f = np.fft.rfftfreq(len(x), 1./24000)
        return np.linalg.norm(np.fft.rfft(x*np.hanning(len(x)))[(f >= 160) & (f <= 210)])

    assert upper(b) > 2*upper(a)
    assert abs(b[-1]) < .002


@pytest.mark.parametrize("rate", [8000, 24000, 44100, 96000])
@pytest.mark.parametrize("name,control", CONTACTS)
def test_studio_contact_preserves_clock_and_energy(rate, name, control):
    source = RockKit.acoustic()
    changed = replace(source, **{control: .75})
    assert control not in source.to_spec()
    assert build_instrument(changed.to_spec()) == changed
    a = stroke(name, kit=source, sr=rate)
    b = stroke(name, kit=changed, sr=rate)
    assert len(a) == len(b) and np.isfinite(b).all() and np.max(abs(b)) < 1.
    assert not np.array_equal(a,b)
    n = round(.1*rate)
    assert np.linalg.norm(a[:n]) == pytest.approx(np.linalg.norm(b[:n]), rel=1.e-4)
    np.testing.assert_array_equal(b, stroke(name, kit=source, sr=rate, **{control: .75}))
    np.testing.assert_array_equal(a, stroke(name, kit=changed, sr=rate, **{control: 0.}))
    for unchanged in ("snare", "tom_hi", "tom_mid", "tom_lo", "hat"):
        np.testing.assert_array_equal(stroke(unchanged, kit=source, sr=rate), stroke(unchanged, kit=changed, sr=rate))


@pytest.mark.parametrize("name,control", CONTACTS)
def test_studio_contact_bounds(name, control):
    for value in (True, -.2, 1.01, np.inf):
        with pytest.raises(ValueError):
            RockKit.acoustic(**{control: value})
        with pytest.raises(ValueError):
            stroke(name, **{control: value})
    with pytest.raises(ValueError):
        RockKit(**{control: 1.})
    with pytest.raises(ValueError):
        stroke("snare", **{control: 1.})
    with pytest.raises(ValueError):
        stroke(name, shell_model="legacy", **{control: 1.})
    np.testing.assert_array_equal(stroke(name, **{control: 1.}),
                                  stroke(name, kit=RockKit(), shell_model="studio", **{control: 1.}))


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize("name", sorted(SHELLS))
def test_waveform_range(name, rate):
    y = stroke(name, sr=rate, vel=1.0)
    assert np.isfinite(y).all() and 0.1 < abs(y).max() < 0.9
    assert len(y) <= round(STUDIO.release_time() * rate)
    assert abs(y[-1]) < 1.0e-6
    assert not stroke(name, sr=rate, vel=0.0, decay=0.15).any()


@pytest.mark.parametrize("name", sorted(SHELLS))
def test_controls(name):
    old = RockKit()
    x = stroke(name, seed=12)
    assert not np.array_equal(x, stroke(name, seed=13))
    assert np.array_equal(x, stroke(name, seed=12))
    assert not np.array_equal(x, stroke(name, seed=12, hit_position=0.79))
    np.testing.assert_array_equal(x, stroke(name, kit=old, seed=12, shell_model="studio"))
    np.testing.assert_array_equal(stroke(name, kit=old), stroke(name, shell_model="legacy"))
    np.testing.assert_array_equal(
        stroke(name, kit=replace(STUDIO, tune=2.0, decay=0.83)), stroke(name, tune=2.0, decay=0.83)
    )
    assert len(stroke(name, decay=1.42)) > len(x)
    assert not np.array_equal(x, stroke(name, tune=3.0, seed=12))


@pytest.mark.parametrize("name", sorted(SHELLS))
def test_energy_tracks_velocity(name):
    for seed in [451, 452, 453]:
        levels = []
        for v in [0.10, 0.20, 0.47, 0.74, 0.92, 0.98, 1.0]:
            x = stroke(name, vel=v, seed=seed, sr=16000)
            levels.append(np.linalg.norm(x[:1600]))
        assert (np.diff(levels) > 0.0).all()


def dominant(y, sr, a, b):
    w = y[round(sr * a) : round(sr * b)]
    p = abs(np.fft.rfft(w * np.hanning(len(w)), sr * 2)) ** 2
    return (p[90:450].argmax() + 90) / 2


@pytest.mark.parametrize("tom", sorted(PITCH))
def test_two_rates_and_upper_modes(tom):
    sr = 24000
    soft = stroke(tom, vel=0.2)
    hard = stroke(tom, vel=1.0)
    assert dominant(hard, sr, 0.008, 0.075) > dominant(soft, sr, 0.008, 0.075) + 5.0
    rest = PITCH[tom][0]
    for x in (soft, hard):
        assert abs(dominant(x, sr, 0.73, 1.05) - rest) < 3.0
    flat = stroke(tom, tom_glide=0.0)
    assert abs(dominant(flat, sr, 0.05, 0.17) - rest) < 3.0
    bright = stroke(tom, tom_damping=0.8, tom_modes=32)
    assert not np.array_equal(bright, stroke(tom))
    start = round(0.3 * sr)
    w = bright[start : start + 4800]
    mid = abs(np.fft.rfft(w * np.hanning(len(w))))[180:300]
    assert mid.max() > 0.001


def test_kick_controls_and_tone():
    for key in ("kick_body", "kick_damping", "click"):
        assert not np.array_equal(stroke("kick"), stroke("kick", kit=replace(STUDIO, **{key: 0.17})))
    soft = stroke("kick", vel=0.2)
    hard = stroke("kick", vel=0.98)

    def click(x):
        p = abs(np.fft.rfft(x[:2400])) ** 2
        return p[200:700].sum() / p.sum()

    assert click(hard) > click(soft) * 3.0


@pytest.mark.parametrize("name", ["snare", "rim", "hat", "pedal_hat", "open_hat", "crash", "ride", "cowbell"])
def test_unaffected_kit(name):
    np.testing.assert_array_equal(stroke(name, kit=RockKit()), stroke(name))


def test_floor_midi_and_score(tmp_path):
    assert GM_DRUMS["tom_floor"] == 41
    assert "shell_model" not in RockKit().to_spec()
    assert build_instrument(STUDIO.to_spec()) == STUDIO
    assert np.isfinite(stroke("tom_floor", kit=DrumKit())).all()
    notes = [
        (0, hit("tom_floor")),
        (0.5, Note(50, 0.17, 0.55).param(sound="tom_hi", hit_position=0.64)),
        (1.0, Note(36, 0.1, 0.79).param(sound="kick", shell_model="legacy")),
    ]
    song = Song(Track("kit", STUDIO)(place(notes)), bpm=99, sample_rate=16000, seed=629)
    score = song.compile()
    other = Score.from_json(score.to_json())
    assert score == other
    np.testing.assert_array_equal(render_score(score).audio, render_score(other).audio)
    assert sorted(e.pitch for e in read_midi_performance(song.export_midi(tmp_path / "floor.mid")).notes) == [
        36,
        41,
        50,
    ]


def test_model_validation():
    with pytest.raises(ValueError, match="shell_model"):
        RockKit(shell_model="struck")
    with pytest.raises(ValueError, match="shell_model"):
        stroke("snare", shell_model="studio")
    with pytest.raises(ValueError, match="shell_model"):
        stroke("kick", shell_model="other")
    with pytest.raises(ValueError, match="hit_position"):
        stroke("kick", kit=RockKit(), hit_position=0.25)
    with pytest.raises(ValueError, match="hit_position"):
        stroke("ride", hit_position=0.25)
    for x in [np.nan, True, -0.3, 1.01]:
        with pytest.raises(ValueError, match="hit_position"):
            stroke("tom_floor", hit_position=x)
