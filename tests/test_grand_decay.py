from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Piano, Score, Song, Track
from notes.ears import GrandStrike, fit_grand_decay
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.grand import fundamental_loss, modes


def audio(source, key, rate=48000):
    return source.voice(
        Voice(440.0 * 2 ** ((key - 69) / 12), key, 1.5, 0.65, {}), RenderContext(rate, 100.0), np.random.default_rng(42)
    )


def test_known_loss_and_invalid_inputs():
    base = Piano.grand(register_model="balanced")
    changed = replace(base, fundamental_loss=(4.0, -3.0))
    notes = []
    for key in (65, 78, 94, 96):
        y = audio(changed, key)
        notes.append(GrandStrike(np.stack([y, -y]) * 0.25, 48000, key, 0.65))
    fitted = fit_grand_decay(base, notes)
    assert fitted.fundamental_loss == pytest.approx((3.2, -2.4), abs=0.35)
    assert fitted.used == (2, 2)
    assert fit_grand_decay(base, notes[:1]).fundamental_loss == (0.0, 0.0)
    for kwargs in (
        dict(audio=np.zeros(70000)),
        dict(audio=np.random.default_rng(2).normal(size=72000)),
        dict(rate=0),
        dict(pitch=48),
        dict(velocity=np.nan),
        dict(audio=notes[0].audio[:, :200]),
    ):
        with pytest.raises(ValueError):
            fit_grand_decay(base, [replace(notes[0], **kwargs)])


def test_only_fundamental_changes_and_loss_is_bounded():
    assert fundamental_loss(57, (4.0, -2.0)) == 0.0
    assert fundamental_loss(90, (4.0, -2.0)) == 1.0
    h = np.arange(1.0, 9.0)
    hz = h * 440.0
    args = (69, 0.5, h, hz, np.full(8, 7.0), 8.0)
    a, b, c = modes(*args)
    for delta in (-10.0, 5.0):
        x, y, z = modes(*args, fundamental_db=delta)
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(c, z)
        np.testing.assert_array_equal(b[1:], y[1:])
        assert 0 < y[0] <= 2 * b[0]
        assert 60 / y[0] == pytest.approx(max(30 / b[0], 60 / b[0] + delta))


def test_grand_loss_serialization_and_repetition():
    p = Piano.grand(register_model="balanced", damper_model="graded", restrike=1.0)
    assert "fundamental_loss" not in p.to_spec()
    tuned = replace(p, fundamental_loss=[3.0, -4.0])
    assert build_instrument(tuned.to_spec()) == tuned
    np.testing.assert_array_equal(audio(p, 56, 16000), audio(tuned, 56, 16000))
    np.testing.assert_allclose(
        audio(tuned, 78, 24000), audio(replace(tuned, ring_method="direct"), 78, 24000), atol=1.0e-7
    )
    track = Track("p", tuned, sustain_pedal=((0.0, 1.0), (0.7, 0.0)))
    score = Song(track(Note(72, 0.3) + Note(72, 0.45)), bpm=60, sample_rate=24000).compile()
    x = render_score(score).audio
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x, render_score(Score.from_json(score.to_json())).audio)
    for bad in (None, (), (1.0,), (0.0, True), (np.nan, 1.0), (1.0, -11.0)):
        with pytest.raises(ValueError, match="fundamental_loss"):
            replace(p, fundamental_loss=bad)
    with pytest.raises(ValueError, match="fundamental_loss"):
        Piano(fundamental_loss=(1.0, 2.0))
