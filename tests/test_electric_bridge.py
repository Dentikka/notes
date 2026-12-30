from dataclasses import replace

import numpy as np
import pytest
from notes import Note, SingleCoilGuitar, Song, Track, TwoStageDrive, place
from notes.engine import RenderContext, build_instrument, render_score
from notes.engine.electric_bridge import excitation, modes
from notes.engine.mixer import _render_voices
from notes.engine.open_strings import extra_tail
from notes.ir import Score

RATE = 22050


def test_wide_colour_changes_upper_modes_without_moving_the_low_end():
    from notes.engine.round_pick import wide_colour

    base = SingleCoilGuitar.wide_pick(amplified=False)
    tuned = replace(base, wide_colour=1.)
    assert "wide_colour" not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, -1., 1.1, np.nan, [0.]*5, [np.nan]*6):
        with pytest.raises(ValueError, match="wide_colour"):
            replace(base, wide_colour=bad)
    for maker in (SingleCoilGuitar.round_pick, SingleCoilGuitar.dual_pick):
        with pytest.raises(ValueError, match="wide_colour"):
            maker(wide_colour=.5)
    freq = np.array([110., 440., 2400., 6000.])
    for i in range(6):
        gain = wide_colour(i, freq, 1.)
        np.testing.assert_array_equal(gain[[0, 1, 3]], np.ones(3))
        assert 0. < gain[2] < 1.
    line = [(0, Note(69, .65, .75).param(string=1))]
    assert not np.array_equal(mono(base, line), mono(tuned, line))
    high = replace(base, wide_colour=[1., 1., 1., 0., 0., 0.])
    assert build_instrument(high.to_spec()) == high
    np.testing.assert_array_equal(mono(high, line), mono(tuned, line))
    low = [(0, Note(47, .65, .75).param(string=6))]
    np.testing.assert_array_equal(mono(high, low), mono(base, low))


def mono(src, notes, a4=440.0):
    s = Song(
        Track("part", src)(place(notes)), tempo=[(0, 60), (0.4, 120)], a4=a4, sample_rate=RATE, loudness=None, seed=432
    ).compile()
    ctx = RenderContext(RATE, 60.0, a4=a4, seed=432)
    return _render_voices(src, s.events_of("part"), s.tempo_map(), ctx, RATE * 2, "part")


@pytest.mark.parametrize("maker", [SingleCoilGuitar.round_pick, SingleCoilGuitar.wide_pick])
def test_extended_return_has_upper_open_modes_and_obeys_fingering(maker):
    dry = maker(amplified=False)
    wet = replace(dry, sympathetic=2.0, sympathetic_model="extended")
    assert build_instrument(wet.to_spec()) == wet
    assert "sympathetic_model" not in dry.to_spec()
    assert extra_tail(wet) == pytest.approx(4.9)
    for a4 in (432.0, 440.0):
        note = Note(73, 0.32, 0.72).param(string=2)
        plain = mono(dry, [(0, note)], a4)
        np.testing.assert_array_equal(plain, mono(wet, [(0, note.param(damp_strings=(1, 3, 4, 5, 6)))], a4))
        np.testing.assert_array_equal(plain, mono(replace(wet, sympathetic=0.0), [(0, note)], a4))
        tail = mono(wet, [(0, note.param(damp_strings=(1, 3, 4, 5)))], a4) - plain
        assert np.std(tail[RATE:]) < np.std(tail[1000:RATE])
        wave = tail[round(0.48 * RATE) : round(1.48 * RATE)]
        spec = abs(np.fft.rfft(wave * np.hanning(len(wave)), RATE * 4))
        freqs = list(modes(5, a4 * 2 ** (-29 / 12), maker == SingleCoilGuitar.wide_pick))
        for index in (0, 3, 6, 9):
            hz = freqs[index][0]
            lo = round(4 * hz) - 12
            location = np.argmax(spec[lo : lo + 25])
            assert abs((lo + location) / 4 - hz) < 0.3
        assert not mono(wet, [(0, Note(69, 0.3, 0.0).param(string=1))]).any()


def test_transfer_depends_on_playing_string_and_double_stops_add():
    a = [(22, 0, 0.4)]
    b = [(22, 1, 0.6)]
    for wide in (False, True):
        low = excitation(a + b, 5, 80, wide)
        assert np.count_nonzero(low) == 1
        np.testing.assert_array_equal(low, excitation(a, 5, 80, wide) + excitation(b, 5, 80, wide))
        assert not excitation(a, 0, 80, wide).any()
        assert excitation(a, 5, 80, wide)[22] / 0.4 != excitation(b, 5, 80, wide)[22] / 0.6


def test_chord_and_hand_stop_roundtrip():
    src = SingleCoilGuitar.wide_pick(
        sympathetic=1.6, sympathetic_model="extended", drive_stage=TwoStageDrive.drop_kick("soft", input_db=-24.0)
    )
    music = Note(67, 0.34, 0.8).param(string=1) | Note(60, 0.41, 0.69).param(string=2)
    s = Song(Track("test", src)(music), bpm=110, sample_rate=RATE, loudness=None).compile()
    a = render_score(s, workers=1)
    b = render_score(Score.from_json(s.to_json()), workers=1)
    np.testing.assert_array_equal(a.audio, b.audio)
    assert np.isfinite(a.audio).all() and np.std(a.audio) > 1.0e-6
    note = Note(68, 0.21, 0.7).param(string=1, damp_strings=(2, 3, 4, 5))
    stop = Note(40, 0.3, 0.0).param(string=6, damp_strings=(1, 2, 3, 4, 5))
    y = mono(src, [(0, note), (0.8, stop)])
    assert np.std(y[round(0.45 * RATE) : round(0.55 * RATE)]) > 1.0e-6
    assert not np.any(y[round(0.6 * RATE) :])


def test_exclude_incompatible_modes():
    with pytest.raises(ValueError, match="extended"):
        SingleCoilGuitar.nickel_neck(sympathetic_model="extended")
    with pytest.raises(ValueError, match="sympathetic_model"):
        SingleCoilGuitar.round_pick(sympathetic_model="bad")
