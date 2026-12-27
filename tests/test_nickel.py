"""Neck pickup and palm articulation invariants. No calibration audio required."""

from dataclasses import replace

import numpy as np
import pytest
from notes import Note, PedalDrive, SingleCoilGuitar, Song, Track, place
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.coil import OPEN
from notes.engine.nickel import MUTE, RING, closure, excitation, late_rates, rates
from notes.ir import Score

NECK = SingleCoilGuitar.nickel_neck(amplified=False)


def test_treble_does_not_change_loaded_or_wound_strings():
    initial = replace(NECK, treble_sustain=0.)
    spec = initial.to_spec()
    assert 'treble_sustain' not in spec and build_instrument(spec) == initial
    for i in range(1, 7):
        np.testing.assert_array_equal(pluck(NECK, string=i, palm_mute=True),
                                      pluck(initial, string=i, palm_mute=True))
        if i >= 4:
            np.testing.assert_array_equal(pluck(NECK, string=i), pluck(initial, string=i))
    for invalid in [True, -1., 1.01, np.inf, np.nan]:
        with pytest.raises(ValueError, match='treble_sustain'):
            replace(NECK, treble_sustain=invalid)
    with pytest.raises(ValueError, match='treble_sustain'):
        SingleCoilGuitar(treble_sustain=.5)


def test_extended_overtones_still_decay():
    hz = np.arange(1., 57.)*440.
    loss = rates(RING, 0, np.arange(1., 57.), 2.**(5/12), 440., False)
    lower = late_rates(0, hz, loss, 1.)
    assert np.all(lower > 0) and np.all(lower <= loss)
    np.testing.assert_array_equal(lower[:2], loss[:2])
    assert lower[5] < .4*loss[5]

    def levels(amount):
        inst = replace(NECK, treble_sustain=amount, polarization=0., pitch_attack=0., pick_noise=0.)
        y = pluck(inst, string=1, fret=5, dur=.8)
        result = []
        for start in [0, 4800, 12000]:
            frame = y[start:start+2400]
            p = abs(np.fft.rfft(frame*np.hanning(len(frame))))**2
            result.append(p[230:400].sum())
        return result

    slow, fast = levels(1.), levels(0.)
    assert slow[0] > slow[1] > slow[2] > 4.*fast[2]


def pluck(g=NECK, *, sr=24000, dur=0.4, string=2, fret=5, velocity=0.75, seed=57, **params):
    midi = OPEN[string - 1] + fret
    v = Voice(440.0 * 2 ** ((midi - 69) / 12), midi, dur, velocity, {"string": string, **params})
    return g.voice(v, RenderContext(sr, 90), np.random.default_rng(seed))


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize("muted", [False, True])
def test_range(rate, muted):
    for string in range(1, 7):
        for fret in (0, 12, 22):
            y = pluck(sr=rate, string=string, fret=fret, palm_mute=muted, dur=0.052, slide=-1.0, vibrato=0.11)
            assert y.size == round(rate * 0.052) + round(rate * 0.06)
            assert np.isfinite(y).all() and np.max(abs(y)) > 0.0007
            assert np.max(abs(y[-4:])) < 0.01


def test_pickup_null_and_positive_losses():
    h = np.arange(1.0, 57.0)
    r = 2 ** (np.arange(23.0)[:, None] / 12)
    for i, pitch in enumerate(OPEN):
        hz = 440 * 2 ** ((pitch - 69) / 12) * r
        for par in (MUTE, RING):
            db, signs = excitation(par, i, h, r, None, None)
            loss = rates(par, i, h, r, hz, par is MUTE)
            assert db.shape == loss.shape == (23, 56)
            assert np.all(np.isfinite(db + loss + signs)) and np.all(loss > 0)
            if par is RING:
                second = db[:, 1] - db[:, 0]
                assert second[0] > -1.0
                assert second[15] < -22.0
                assert second[20] - second[15] > 9.0


def test_notch_survives_render_and_moves_with_pickup():
    def contrast(fret, g=NECK):
        p = OPEN[2] + fret
        f = 440 * 2 ** ((p - 69) / 12)
        y = pluck(g, string=3, fret=fret)
        win = y[180:2700]
        spec = abs(np.fft.rfft(win * np.hanning(len(win)), 24000))

        def peak(x):
            return np.max(spec[round(x) - 7 : round(x) + 8])

        return 20.0 * np.log10(peak(2 * f) / peak(f))

    assert contrast(0) - contrast(15) > 16.0
    assert contrast(20) - contrast(15) > 6.0
    assert abs(contrast(13, replace(NECK, pickup_position=0.12)) - contrast(13)) > 5.0


def test_closure_rate_is_smooth_and_has_an_independent_time():
    t = np.arange(12001) / 24000.0
    db = closure(MUTE, 1, 1.0, t, 0.1)
    assert np.all(db[:2401] == 0.0)
    assert np.all(np.diff(db) >= 0.0)
    assert db[2401] < 0.0001 and db[-1] > 100.0
    assert np.ptp(np.diff(db[3200:])) < 1.0e-10
    a = pluck(palm_mute=True, palm_close=0.045)
    b = pluck(palm_mute=True, palm_close=0.21)
    # No note-dependent phase reset before the palm comes down.
    np.testing.assert_array_equal(a[:1080], b[:1080])
    assert np.linalg.norm(a[3400:4550]) < 0.08 * np.linalg.norm(b[3400:4550])
    softer = pluck(palm_mute=True, palm_close=0.045, palm_pressure=0.35)
    assert np.linalg.norm(softer[3400:4550]) > np.linalg.norm(a[3400:4550])


@pytest.mark.parametrize("muted", [False, True])
def test_touch_and_gate(muted):
    params = dict(palm_mute=muted)
    assert not pluck(velocity=0.0, **params).any()
    assert not pluck(replace(NECK, level=0.0), **params).any()
    with pytest.raises(ValueError, match="release"):
        replace(NECK, release=0.)
    tiny = pluck(replace(NECK, release=.001), dur=.000001, **params)
    assert tiny.size == 24 and np.isfinite(tiny).all()
    ref = pluck(**params)
    assert np.array_equal(ref, pluck(**params))
    assert not np.array_equal(ref, pluck(seed=99, **params))
    for control in (dict(stiffness=0.0), dict(pick_position=0.12), dict(pick_hardness=0.5), dict(legato=True)):
        assert not np.array_equal(ref, pluck(**params, **control))
    if muted:
        for control in (
            dict(mute_loss_tilt=0.42),
            dict(mute_brightness=0.32),
            dict(mute_rise=0.01),
            dict(mute_decay=0.4),
        ):
            assert not np.array_equal(ref, pluck(**params, **control))
    else:
        assert np.linalg.norm(pluck(replace(NECK, sustain=1.6))[6000:]) > np.linalg.norm(ref[6000:])


@pytest.mark.parametrize("bad", [False, -1.0, np.inf, np.nan, None, "0.5", 31.0])
def test_invalid_closure(bad):
    with pytest.raises(ValueError, match="palm_close"):
        pluck(palm_mute=True, palm_close=bad)


def test_wrong_articulation():
    for g in (NECK, SingleCoilGuitar(), SingleCoilGuitar.flatwound(palm_model="contact")):
        with pytest.raises(ValueError, match="palm_close"):
            pluck(g, palm_close=0.13)
        if g is not NECK:
            with pytest.raises(ValueError, match="palm_close"):
                pluck(g, palm_close=0.13, palm_mute=True)
    with pytest.raises(ValueError, match="mute"):
        pluck(mute_rise=0.05)
    for options in [dict(pickup="bridge"), dict(palm_model="waveguide"), dict(fret_damping=1.0)]:
        with pytest.raises(ValueError):
            replace(NECK, **options)


def test_mixed_phrase_round_trip():
    drive = PedalDrive.rodent(0.62, 0.61)
    g = SingleCoilGuitar.nickel_neck(drive_stage=drive, cabinet="combo")
    assert g.inserts()[1] == drive
    assert build_instrument(g.to_spec()) == g
    punch = Note(48, 0.52, 0.62).param(string=5, palm_mute=True, palm_close=0.112)
    phrase = place([(0, punch), (0.38, Note(50, 0.47, 0.74).param(string=5, bend=2.0, bend_time=0.18)), (0.87, punch)])
    score = Song(Track("neck", g)(phrase), bpm=110, sample_rate=24000, seed=240).compile()
    after = Score.from_json(score.to_json())
    assert score == after
    np.testing.assert_array_equal(render_score(score).audio, render_score(after).audio)
