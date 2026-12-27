"""Playback invariants for the optional electric palm contact model."""

from dataclasses import replace

import numpy as np
import pytest
from notes import Note, PedalDrive, SingleCoilGuitar, Song, Track, place
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.coil import OPEN
from notes.engine.coil_palm import COEFFICIENTS, palm_modes
from notes.ir import Score


def pluck(inst, *, string=5, fret=5, sr=24000, velocity=0.75, seed=35, dur=0.37, muted=True, **kw):
    pitch = OPEN[string - 1] + fret
    v = Voice(440.0 * 2 ** ((pitch - 69) / 12), pitch, dur, velocity, dict(string=string, palm_mute=muted, **kw))
    return inst.voice(v, RenderContext(sr, 100), np.random.default_rng(seed))


CONTACT = SingleCoilGuitar.flatwound(palm_model="contact")


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
def test_across_fretboard(rate):
    for string in range(1, 7):
        for fret in (0, 12, 22):
            y = pluck(CONTACT, string=string, fret=fret, sr=rate, dur=0.052, slide=-1.0, vibrato=0.11)
            assert y.size == round(rate * 0.052) + round(rate * 0.06)
            assert np.isfinite(y).all() and 0.001 < np.max(abs(y)) < 0.8
            assert np.max(abs(y[-4:])) < 0.01


def test_palm_contact_opt_in_and_nominal_ring():
    old = SingleCoilGuitar.flatwound()
    assert "palm_model" not in old.to_spec() and "palm_pressure" not in old.to_spec()
    assert build_instrument(old.to_spec()) == old
    assert not np.array_equal(pluck(CONTACT), pluck(old))
    for legato in (False, True):
        np.testing.assert_array_equal(
            pluck(CONTACT, muted=False, legato=legato), pluck(old, muted=False, legato=legato)
        )
    assert np.array_equal(pluck(CONTACT, palm_pressure=2.0), pluck(replace(CONTACT, palm_pressure=2.0)))
    assert not pluck(CONTACT, velocity=0.0).any()
    assert not pluck(replace(CONTACT, level=0.0)).any()


def test_loss_rate_geometry():
    for index in range(6):
        _, loss = palm_modes(COEFFICIENTS, index, np.arange(1.0, 57.0), 2.0 ** (np.arange(23.0)[:, None] / 12.0))
        assert np.isfinite(loss).all()
        assert np.all(loss > 0.0) and np.all(np.diff(loss, axis=0) > 0.0) and np.all(np.diff(loss, axis=1) > 0.0)
        assert loss[12, 0] > 2 * loss[0, 0]


def test_pressure_and_damping_are_audible_after_attack():
    tone = replace(CONTACT, polarization=0.0, pick_noise=0.0)

    def tail(x):
        return np.linalg.norm(x[4500:6500]) / np.linalg.norm(x[100:1200])

    assert tail(pluck(tone, palm_pressure=2.2)) < 0.25 * tail(pluck(tone, palm_pressure=0.6))
    assert tail(pluck(tone, mute_decay=0.4)) < 0.2 * tail(pluck(tone, mute_decay=1.6))
    assert not np.array_equal(pluck(tone, mute_loss_tilt=0.4), pluck(tone))
    assert not np.array_equal(pluck(tone, mute_brightness=0.23), pluck(tone))
    assert not np.array_equal(pluck(tone, pick_position=0.21), pluck(tone))
    assert not np.array_equal(pluck(tone, pick_hardness=0.5), pluck(tone))
    assert not np.array_equal(pluck(tone), pluck(tone, seed=5))
    np.testing.assert_array_equal(pluck(CONTACT, legato=True), pluck(replace(CONTACT, pick_noise=0.0), legato=True))
    y = pluck(CONTACT)
    assert np.linalg.norm(pluck(CONTACT, mute_rise=0.017)[:120]) < 0.25 * np.linalg.norm(y[:120])
    np.testing.assert_array_equal(pluck(CONTACT, contact=0.0)[1100:], y[1100:])


def test_tuning_bend_and_controlled_fundamental_loss():
    inst = replace(CONTACT, pick_noise=0.0, polarization=0.0, pitch_attack=0.0)
    # Slow the decay to measure the carrier separately from early upper partials.
    for bend in (0.0, 2.0):
        x = pluck(inst, string=4, fret=10, dur=0.70, mute_decay=2.0, bend=bend, bend_time=0.09)

        def partial(start, signal=x):
            frame = signal[start : start + 4800]
            p = abs(np.fft.rfft(frame * np.hanning(4800), 48000))
            return p.argmax() * 0.5, p.max()

        f, a = partial(3600)
        _, b = partial(9600)
        assert abs(f - 440 * 2 ** ((60 + bend - 69) / 12)) < 0.7
        assert abs(20 * np.log10(b / a) + 7.5) < 0.2


@pytest.mark.parametrize(
    ("param", "value"),
    [
        ("palm_pressure", 0.1),
        ("palm_pressure", True),
        ("palm_pressure", np.nan),
        ("mute_decay", 0.0),
        ("mute_decay", np.inf),
        ("mute_loss_tilt", 0.97),
        ("mute_brightness", None),
        ("mute_rise", -0.1),
    ],
)
def test_bad_note(param, value):
    with pytest.raises(ValueError, match=param):
        pluck(CONTACT, **{param: value})


def test_pressure_requires_contact():
    with pytest.raises(ValueError):
        SingleCoilGuitar(palm_model="missing")
    with pytest.raises(ValueError):
        SingleCoilGuitar(palm_pressure=2.0)
    with pytest.raises(ValueError):
        pluck(CONTACT, muted=False, palm_pressure=0.9)
    with pytest.raises(ValueError):
        pluck(SingleCoilGuitar(), palm_pressure=0.9)


def test_score_repluck_and_drive():
    stage = PedalDrive.rodent(0.71, 0.72)
    guitar = replace(CONTACT, palm_pressure=1.1, drive_stage=stage)
    assert build_instrument(guitar.to_spec()) == guitar
    muted = Note(49, 0.5, 0.75).param(string=5, palm_mute=True, palm_pressure=0.8)
    ring = Note(52, 0.4, 0.80).param(string=5)
    music = Track("electric", guitar)(place([(0, muted), (0.27, ring)]))
    score = Song(music, bpm=106, sample_rate=24000, seed=429).compile()
    other = Score.from_json(score.to_json())
    assert score == other
    np.testing.assert_array_equal(render_score(score).audio, render_score(other).audio)
    assert guitar.inserts()[1] == stage
    assert guitar.choke_group_for(49, {"string": 5}) == guitar.choke_group_for(52, {"string": 5})


def test_combo_mic_has_a_quiet_stereo_return_and_round_trips():
    from notes import Cabinet, Room

    room = Room.combo_mic()
    ctx = RenderContext(24000, 84)
    silence = np.zeros(24000)
    assert not room.process(silence, ctx).any()
    impulse = silence.copy()
    impulse[0] = 1.
    result = room.process(impulse, ctx)
    assert result.shape == (2, 24000)
    np.testing.assert_allclose(result[:, 0], 1., atol=1e-6)
    assert not np.array_equal(result[0], result[1])
    assert 0.001 < np.linalg.norm(result[:, 4800:]) < .16
    assert room.tail(ctx) >= 1.2*room.decay
    fx = (Cabinet(model="combo", room=0.), room)
    track = Track("electric", replace(CONTACT, amplified=False), fx=fx)
    score = Song(track(Note(52, .12, .68).param(string=5, palm_mute=True)), sample_rate=24000).compile()
    copy = Score.from_json(score.to_json())
    np.testing.assert_array_equal(render_score(score).audio, render_score(copy).audio)
