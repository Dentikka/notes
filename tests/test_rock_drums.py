import numpy as np
import pytest
from notes import Note, RockKit, Song, Track
from notes.engine import RenderContext, Voice, render_score
from notes.engine.drum_physics import MEMBRANE_RATIOS, membrane, wash
from notes.ir import Score

SR = 44100
SOUNDS = ("kick", "snare", "rim", "tom_lo", "tom_mid", "tom_hi", "hat", "pedal_hat", "open_hat", "crash", "ride",
          "clap", "cowbell")


def _hit(sound, vel=0.8, seed=0, **kw):
    return RockKit(**kw).voice(Voice(0.0, 0.0, 0.1, vel, {"sound": sound}), RenderContext(sr=SR, bpm=120),
                               np.random.default_rng(seed))


def _centroid(y):
    spec = np.abs(np.fft.rfft(y))
    return float(np.sum(spec * np.fft.rfftfreq(y.size, 1 / SR)) / np.sum(spec))


def test_snare_mode_pitch_and_json():
    modes = [[366., .3, .19]]
    kit = RockKit(snare_modes=modes)
    modes[0][0] = 400.
    assert kit.snare_modes == ((366., .3, .19),)
    for tune, hz in [(0, 366), (12, 732)]:
        hit = _hit('snare', snare_modes=kit.snare_modes, tune=tune)
        tail = hit[SR//4:SR//2]
        assert abs(np.argmax(abs(np.fft.rfft(tail*np.hanning(len(tail)), SR))) - hz) <= 1
    score = Song(Track('drums', kit)(Note(38, .2, params={'snare_modes': modes})), sample_rate=8000).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    reset = kit.voice(Voice(0., 38., .1, .8, {'snare_modes': []}), RenderContext(SR, 120), np.random.default_rng(0))
    np.testing.assert_array_equal(reset, _hit('snare'))


@pytest.mark.parametrize('row', [(366.,), (np.nan, .1, .2), (400, True, .2), (400, .1, 0.)])
def test_snare_mode_validation(row):
    with pytest.raises(ValueError, match='snare_modes'):
        RockKit(snare_modes=[row])


def test_direct_wires_decay_and_isolation():
    kit = RockKit(resonant_snare=True, wire_brightness=.6)
    ctx = RenderContext(SR, 60)
    waves = []
    for tau in (.03, .15):
        v = Voice(146., 38., .1, .7, {'wire_tau': tau})
        y = kit.voice(v, ctx, np.random.default_rng(42))
        waves.append(y)
        np.testing.assert_array_equal(y, _hit('snare', .7, 42, resonant_snare=True,
                                              wire_brightness=.6, wire_tau=tau))
    assert np.linalg.norm(np.diff(waves[1][SR//4:])) > 2*np.linalg.norm(np.diff(waves[0][SR//4:]))
    np.testing.assert_array_equal(_hit('snare', wires=0), _hit('snare', wires=0, wire_brightness=1.))
    with pytest.raises(ValueError, match='snare sound'):
        kit.voice(Voice(0., 36., .1, .8, {'wire_tau': .1}), ctx, np.random.default_rng(0))


@pytest.mark.parametrize('key,value', [('wire_tau', 0), ('wire_tau', np.inf),
                                       ('wire_brightness', True), ('wire_brightness', np.nan)])
def test_wire_controls_reject_invalid_values(key, value):
    with pytest.raises(ValueError, match=key):
        RockKit(**{key: value})


def test_resonant_snare_tail_and_per_note_override():
    ctx = RenderContext(SR, 120)
    kit = RockKit(damped_snare=True)
    rng = np.random.default_rng(42)
    control = kit.voice(Voice(0., 38., .1, .9, {}), ctx, rng)
    other = np.random.default_rng(42)
    hit = kit.voice(Voice(0., 38., .1, .9, {'resonant_snare': True}), ctx, other)
    assert other.bit_generator.state == rng.bit_generator.state
    np.testing.assert_array_equal(hit, _hit('snare', vel=.9, seed=42, resonant_snare=True))
    assert np.isfinite(hit).all() and len(hit) == len(control)
    def ring(x):
        tail = x[SR//4:SR//2]
        return abs(np.fft.rfft(tail*np.hanning(len(tail)), SR)[447])

    assert ring(hit) > 2 * ring(control)
    with pytest.raises(ValueError, match='resonant_snare'):
        RockKit(resonant_snare=1)


def test_damped_snare_preserves_other_hits_and_reduces_late_wire_energy():
    np.testing.assert_array_equal(_hit('kick'), _hit('kick', damped_snare=True))
    control = _hit('snare')
    damped = _hit('snare', damped_snare=True)
    assert len(control) == len(damped)
    assert np.linalg.norm(np.diff(damped[SR//3:])) < .2 * np.linalg.norm(np.diff(control[SR//3:]))
    ctx = RenderContext(SR, 120)
    v = Voice(0., 38., .1, .8, {'damped_snare': False})
    np.testing.assert_array_equal(RockKit(damped_snare=True).voice(v, ctx, np.random.default_rng(0)), control)
    with pytest.raises(ValueError, match='damped_snare'):
        RockKit(damped_snare='false')
    with pytest.raises(ValueError, match='snare sound'):
        RockKit().voice(Voice(0., 36., .1, .8, {'damped_snare': True}), ctx, np.random.default_rng(0))


@pytest.mark.parametrize("sound", SOUNDS)
def test_every_rock_kit_sound_renders(sound):
    y = _hit(sound)
    assert y.ndim == 1 and np.isfinite(y).all() and 0.05 < np.max(np.abs(y)) < 1.0


def test_harder_hits_are_brighter_and_every_hit_differs():
    soft, hard = _hit("snare", vel=0.3), _hit("snare", vel=1.0)
    assert _centroid(hard[: SR // 10]) > _centroid(soft[: SR // 10])
    assert not np.allclose(_hit("snare", seed=1), _hit("snare", seed=2))


def test_membrane_rings_at_its_bessel_modes():
    t = np.arange(SR) / SR
    y = membrane(t, 100.0, 0.5, np.random.default_rng(0), strike=1.0, n_modes=4)
    from scipy.signal import find_peaks

    spec = np.abs(np.fft.rfft(y))
    found, _ = find_peaks(spec, distance=8)
    peaks = sorted(found[np.argsort(spec[found])[-4:]])  # 1 Hz bins
    assert np.allclose(peaks, 100.0 * np.array(MEMBRANE_RATIOS[:4]), rtol=0.04)


def test_wash_stays_in_band_and_decays_faster_at_the_top():
    t = np.arange(2 * SR) / SR
    y = wash(t, SR, np.random.default_rng(0), low=2000.0, high=12000.0, tau_low=0.8, tau_high=0.2)

    def band(seg, lo, hi):
        spec = np.abs(np.fft.rfft(seg)) ** 2
        f = np.fft.rfftfreq(seg.size, 1 / SR)
        return spec[(f > lo) & (f < hi)].sum()

    early, late = y[: SR // 4], y[SR // 2 : 3 * SR // 4]
    assert band(early, 50, 300) < 1e-3 * band(early, 2000, 12000)
    assert band(late, 8000, 11000) / band(early, 8000, 11000) < band(late, 2000, 3000) / band(early, 2000, 3000)


def test_room_adds_early_reflections_and_a_short_tail():
    from notes import Room
    from notes.engine.effects.room import room_ir

    ir = room_ir(SR, 0.5, 0.6, 0.5)
    assert ir.shape[0] == 2 and not np.allclose(ir[0], ir[1])  # two mics, decorrelated
    energy = np.cumsum(ir[0] ** 2) / np.sum(ir[0] ** 2)
    assert energy[int(0.005 * SR)] < 0.1 < energy[int(0.03 * SR)] and energy[int(0.3 * SR)] > 0.99
    x = np.zeros(SR // 2)
    x[0] = 1.0
    y = Room(mix=0.3).process(x, RenderContext(sr=SR, bpm=120))
    assert y.shape == (2, x.size) and y[0, 0] == 1.0  # the dry signal passes untouched


def test_kick_modal_controls_change_only_the_kick():
    base = _hit("snare")
    assert np.array_equal(base, _hit("snare", kick_damping=3, kick_body=0))
    normal = _hit("kick")
    damped = _hit("kick", kick_damping=3, kick_body=0)
    assert not np.array_equal(normal, damped)
    def high_over_low(y):
        segment = y[SR//10:SR//3]
        spec = abs(np.fft.rfft(segment*np.hanning(len(segment))))**2
        hz = np.fft.rfftfreq(len(segment),1/SR)
        return spec[(hz>100)&(hz<400)].sum()/spec[(hz>30)&(hz<90)].sum()
    assert high_over_low(damped) < high_over_low(normal)
    for kwargs in ({"kick_damping":0},{"kick_body":float("nan")}):
        with pytest.raises(ValueError):
            RockKit(**kwargs)
