from dataclasses import replace

import numpy as np
import pytest

from notes import Note, Score, SingleCoilGuitar, Song, Track, place
from notes.engine import RenderContext, build_instrument, render_score
from notes.engine.mixer import _render_voices
from notes.engine.pick_return import pairs
from notes.export.midi import write_midi


def instrument(amount=1.0):
    return SingleCoilGuitar.nickel_neck(amplified=False, pick_return=amount)


def line(wire=6, next_wire=6, gate=0.46, step=0.5, legato=False, palm=False):
    first = Note(45, gate, 0.75).param(palm_mute=palm)
    if wire:
        first = first.param(string=wire)
    second = Note(43 if next_wire == 6 else 48, 0.36, 0.83).param(string=next_wire, legato=legato)
    return place([(0, first), (step, second)])


def score(music, amount=1.0, tempo=None):
    return Song(
        Track("g", instrument(amount))(music), bpm=60, tempo=tempo or [], seed=213, sample_rate=24000, loudness=None
    ).compile()


def dry(s, amount=1.0, sr=24000):
    return _render_voices(instrument(amount), s.events, s.tempo_map(), RenderContext(sr, 60.0, seed=213), sr, "g")


def test_specs_and_invalid():
    assert "pick_return" not in instrument(0.0).to_spec()
    assert build_instrument(instrument(0.37).to_spec()) == instrument(0.37)
    for value in (True, np.nan, -1.0, 1.001, "1"):
        with pytest.raises(ValueError):
            instrument(value)
    with pytest.raises(ValueError):
        SingleCoilGuitar(pick_return=1.0)
    with pytest.raises(ValueError):
        replace(instrument(), damp_replucks=False)


@pytest.mark.parametrize(
    "bad",
    [
        dict(legato=True),
        dict(wire=None),
        dict(palm=True),
        dict(gate=0.18),
        dict(step=0.02),
        dict(gate=0.56, next_wire=5),
    ],
)
def test_respect_untouched_notes(bad):
    s = score(line(**bad))
    assert pairs(s.events, s.tempo_map()) == {}
    np.testing.assert_array_equal(dry(s), dry(s, 0.0))


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000])
def test_preparation_does_not_move_the_next_attack(rate):
    s = score(line())
    assert pairs(s.events, s.tempo_map()) == {0: (0.5, -2)}
    untouched = dry(s, 0.0, rate)
    y = dry(s, 1.0, rate)
    np.testing.assert_array_equal(y, dry(s, 1.0, rate))
    np.testing.assert_array_equal(y[: int(0.425 * rate)], untouched[: int(0.425 * rate)])
    np.testing.assert_array_equal(y[rate // 2 :], untouched[rate // 2 :])
    mid = slice(int(0.45 * rate), int(0.46 * rate))
    assert np.linalg.norm(y[mid]) < np.linalg.norm(untouched[mid]) * 0.78
    assert np.isfinite(y).all()


def test_midi_and_ir(tmp_path):
    a = score(line(), tempo=[(0, 60.0), (0.25, 120.0)])
    b = score(line(), 0.0, tempo=[(0, 60.0), (0.25, 120.0)])
    assert pairs(a.events, a.tempo_map()) == {0: (0.375, -2)}
    assert write_midi(a, tmp_path / "a.mid").read_bytes() == write_midi(b, tmp_path / "b.mid").read_bytes()
    np.testing.assert_array_equal(render_score(a).audio, render_score(Score.from_json(a.to_json())).audio)
    s = score(line(next_wire=5))
    assert pairs(s.events, s.tempo_map()) == {0: (0.5, None)}
    assert not np.array_equal(dry(s), dry(s, 0.0))


def test_no_chord_or_silent_destination():
    for phrase in (line() | Note(62, 0.32).param(string=1).shift(0.5), line() | Note(60, 0.41).param(string=2)):
        s = score(phrase)
        assert not pairs(s.events, s.tempo_map())
    s = score(line())
    assert not pairs([s.events[0], replace(s.events[1], vel=0.0)], s.tempo_map())
