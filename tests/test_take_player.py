import importlib
from pathlib import Path

import pytest
from notes import Cello, Note, Song, Track, Violin


def test_solo_parts_must_keep_their_ensemble_clock_and_notes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    player = importlib.import_module("take_player")
    low = Track("low", Cello())(Note(48, 2))
    high = Track("high", Violin())(Note(72, 1).shift(1))
    other = Track("other", Violin())(Note(72, 1).shift(1))

    def score(phrase, bpm=90):
        return Song(phrase, bpm=bpm).compile()

    instruments = ("low", "high")
    first = player.matched_tracks(score(low | high), instruments)
    for name, part in [("low", low), ("high", high)]:
        assert player.matched_tracks(score(part), instruments, first) == {name: first[name]}
    assert player.matched_tracks(score(low | high), ("low",)) == {"low": first["low"]}
    with pytest.raises(ValueError):
        player.matched_tracks(score(high), instruments)
    with pytest.raises(ValueError):
        player.matched_tracks(score(other), instruments, first)
    with pytest.raises(ValueError):
        player.matched_tracks(score(low | high), ("low", "low"))
    with pytest.raises(ValueError):
        player.matched_tracks(score(low, 120), instruments, first)
    with pytest.raises(ValueError):
        player.matched_tracks(score(high.shift(0.01)), instruments, first)
    with pytest.raises(ValueError):
        player.matched_tracks(score(low | high.shift(0.01)), instruments, first)


def test_sweep_comparison_preserves_pulses_strings_and_end_times(monkeypatch):
    from notes import SteelGuitar, strum

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    player = importlib.import_module("take_player")
    track = ("steel",)

    def score(stroke, direction="down", start=0, dur=1, mark=True, frets=(None, 3, 2, 0, 1, 0), vel=0.63):
        phrase = strum(frets, dur, direction=direction, stroke=stroke, vel=vel)
        if mark:
            phrase = phrase.param(strum_group="one")
        return Song(Track("steel", SteelGuitar.concert())(phrase.shift(start))).compile()

    baseline = score("even")
    brushed = score("brush")
    ref = player.matched_tracks(baseline, track, sweeps=True)
    assert player.matched_tracks(brushed, track, ref, sweeps=True) == ref
    with pytest.raises(ValueError):
        player.matched_tracks(brushed, track, player.matched_tracks(baseline, track))
    for changed in (
        score("brush", direction="up"),
        score("brush", start=0.012),
        score("brush", dur=1.1),
        score("brush", mark=False),
        score("brush", frets=(None, 3, 2, 0, 3, 0)),
        score("brush", vel=0.6),
    ):
        with pytest.raises(ValueError):
            player.matched_tracks(changed, track, ref, sweeps=True)
