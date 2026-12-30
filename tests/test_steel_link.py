from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Score, Song, SteelGuitar, Track, place
from notes.ears.pick_envelopes import fit_fret_level
from notes.engine import RenderContext, build_instrument, render_score
from notes.engine.mixer import _render_track
from notes.engine.steel_link import LinkedPluck, Stop, links

SR = 24000
MODEL = SteelGuitar.responsive()
BASE = replace(MODEL, linked_stops=False)


def score(model, notes):
    return Song(
        Track("part", model)(place(notes)), tempo=[(0, 60), (0.2, 120)], seed=324, sample_rate=SR, loudness=None
    ).compile()


def stem(model, notes):
    return _render_track(score(model, notes), "part")[1][0]


def strength(x):
    return np.sqrt(np.mean(x * x))


def test_upper_touch_affects_only_the_pick_and_not_the_sustain():
    model = SteelGuitar.concert(upper_beating=1., peak_softening=1.)
    tuned = replace(model, upper_touch=1.)
    assert 'upper_touch' not in model.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    note = Note(69, .6, .9).param(string=1)
    np.testing.assert_array_equal(stem(model, [(0, note)]), stem(tuned, [(0, note.param(upper_touch=0.))]))
    np.testing.assert_array_equal(stem(tuned, [(0, note)]), stem(model, [(0, note.param(upper_touch=1.))]))
    for bad in (True, 1.1, -.1, np.nan):
        with pytest.raises(ValueError, match='upper_touch'):
            replace(model, upper_touch=bad)
    for wire, key, legato in [(5, 48, False), (1, 69, True), (1, 69, False), (3, 64, False)]:
        v = LinkedPluck(440.*2**((key-69)/12), key, .7, .9, dict(string=wire, legato=legato))
        a, b = [m.voice(v, RenderContext(SR, 90), np.random.default_rng(42)) for m in (model, tuned)]
        if wire > 3 or legato:
            np.testing.assert_array_equal(a, b)
        else:
            assert not np.array_equal(a, b)
            np.testing.assert_array_equal(a[SR//2:], b[SR//2:])


def test_upper_beating_preserves_low_strings_and_linked_detuning():
    model = SteelGuitar.concert()
    tuned = replace(model, upper_beating=1.)
    assert 'upper_beating' not in model.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, 1.1, -.1, np.nan):
        with pytest.raises(ValueError, match='upper_beating'):
            replace(model, upper_beating=bad)
    low = [(0, Note(48, .5).param(string=5))]
    np.testing.assert_array_equal(stem(model, low), stem(tuned, low))
    high = [(0, Note(69, .3).param(string=1)), (.3, Note(72, .5).param(string=1, legato=True))]
    assert not np.array_equal(stem(model, high), stem(tuned, high))
    np.testing.assert_array_equal(stem(replace(model, polarization=0.), high),
                                  stem(replace(tuned, polarization=0.), high))
    a, b = Stop(3000, 100, .7), Stop(3000, 100, .7)
    for pitch, prev, nxt in [(69, None, a), (72, a, b)]:
        v = LinkedPluck(440.*2**((pitch-69)/12), pitch, .2, .7, dict(string=1, legato=prev is not None),
                        incoming=prev, outgoing=nxt)
        tuned.voice(v, RenderContext(SR, 90), np.random.default_rng(pitch))
    assert len(b.phases) >= 6
    assert [r[2] for r in a.phases[:6]] == [r[2] for r in b.phases[:6]]
    assert all(0. < abs(r[2]-1.) <= .00601 for r in a.phases[:6])


def test_join_keeps_old_signal_until_target_and_reduces_the_gap():
    a = Note(57, 0.28, 0.7).param(string=3)
    b = Note(59, 0.35, 0.66).param(string=3, legato=True)
    part = [(0, a), (0.3, b)]
    original = stem(BASE, part)
    playing = stem(MODEL, part)
    start = round(0.25 * SR)
    # At this tempo the 0.02 beat gap spans 10 ms of the old release.
    assert strength(playing[start - 48 : start + 48]) > strength(original[start - 48 : start + 48]) * 2
    np.testing.assert_array_equal(playing[: round(0.19 * SR)], original[: round(0.19 * SR)])
    assert score(MODEL, part).events == score(BASE, part).events


def test_phase_propagation_through_changing_pitch_and_two_polarizations():
    c = RenderContext(SR, 60.0)
    link = Stop(6000, 180, 0.7)
    a = LinkedPluck(220.0, 57.0, 0.24, 0.7, dict(string=3, bend=0.8, bend_time=0.14), outgoing=link)
    n = MODEL.voice(a, c, np.random.default_rng(128))
    assert link.rms > 0 and n[link.offset + link.length - 1] == 0.0
    assert len(link.phases) > 10
    b = LinkedPluck(246.94165, 59.0, 0.19, 0.7, dict(string=3, legato=True), incoming=link)
    first, main = MODEL.voice_with_lead(b, c, np.random.default_rng(50))
    other = replace(b, incoming=replace(link, phases=[]))
    assert first is None
    assert main[0] == 0.0 and np.std(main) > 1.0e-4
    assert np.std(main - MODEL.voice(other, c, np.random.default_rng(50))) > 1.0e-4
    np.testing.assert_array_equal(main, MODEL.voice(b, c, np.random.default_rng(50)))


def test_chain_handles_short_release_and_changes_of_mode_count():
    notes = [
        (0, Note(64, 0.13, 0.61).param(string=1)),
        (0.15, Note(70, 0.14, 0.7).param(string=1, legato=True)),
        (0.29, Note(66, 0.21, 0.65).param(string=1, legato=True)),
    ]
    s = score(replace(MODEL, release=0.001), notes)
    a, b = links(s.events, s.tempo_map(), RenderContext(SR, 60.0), {0: s.events[1].time, 1: s.events[2].time})
    assert a[1] is b[0] and a[2] is b[1]
    result = render_score(s, workers=1)
    assert np.isfinite(result.audio).all() and np.std(result.audio) > 1.0e-4
    np.testing.assert_array_equal(result.audio, render_score(Score.from_json(s.to_json()), workers=1).audio)


@pytest.mark.parametrize("kind", ["new_pick", "different_string", "missing", "silent", "rest", "stop", "chord"])
def test_breaks_and_other_strings_do_not_link(kind):
    a = Note(62, 0.18, 0.7).param(string=3)
    b = Note(64, 0.26, 0.65 if kind != "silent" else 0.0).param(legato=kind != "new_pick")
    if kind != "missing":
        b = b.param(string=2 if kind == "different_string" else 3)
    notes = [(0, a), (0.32 if kind == "rest" else 0.0 if kind == "chord" else 0.2, b)]
    if kind == "stop":
        notes.append((0.17, Note(67, 0.1, 0.0).param(string=1, damp_strings=(3,))))
    np.testing.assert_array_equal(stem(MODEL, notes), stem(BASE, notes))


def test_link_choice_is_explicit_and_validated():
    assert "linked_stops" not in SteelGuitar().to_spec()
    with pytest.raises(ValueError, match="linked_stops"):
        SteelGuitar(linked_stops=1)
    with pytest.raises(ValueError, match="damp_replucks"):
        SteelGuitar.responsive(damp_replucks=False)


def test_unloading_only_on_linked_pull_offs():
    tuned = replace(MODEL, pull_off_damping=1.)
    assert 'pull_off_damping' not in MODEL.to_spec()
    for bad in (True, np.nan, -1., 1.1):
        with pytest.raises(ValueError, match='pull_off_damping'):
            replace(MODEL, pull_off_damping=bad)
    with pytest.raises(ValueError, match='linked_stops'):
        replace(BASE, pull_off_damping=1.)
    for pitch, linked in [(72, True), (67, False), (67, True)]:
        notes = [(0, Note(69, .2, .75).param(string=1)),
                 (.2, Note(pitch, .4, .75).param(string=1, legato=linked))]
        x, y = stem(MODEL, notes), stem(tuned, notes)
        if linked and pitch < 69:
            np.testing.assert_array_equal(x[:round(.18*SR)], y[:round(.18*SR)])
            assert strength(y[round(.21*SR):]) < strength(x[round(.21*SR):])
        else:
            np.testing.assert_array_equal(x, y)


def test_explicit_acoustic_fret_level():
    def play(level, linked=True):
        return stem(MODEL, [(0, Note(69, .2, .65).param(string=1)),
                            (.2, Note(67, .4, .75).param(string=1, legato=linked, fret_level_db=level))])

    start = round(.22*SR)
    assert strength(play(-6.)[start:])/strength(play(-12.)[start:]) == pytest.approx(10**.3)
    for bad in [True, -25., 7., np.nan]:
        with pytest.raises(ValueError, match='fret_level_db'):
            play(bad)
    with pytest.raises(ValueError, match='fret_level_db'):
        play(-6., False)


def test_extended_hold_is_opt_in_and_respects_mutes_and_tempo():
    from notes.engine.open_strings import _blocked

    long = replace(MODEL, legato_gap=.165)
    assert 'legato_gap' not in MODEL.to_spec()
    first = Note(69, .1, .7).param(string=1)
    second = Note(67, .4, .7).param(string=1, legato=True)
    # 100 ms before the tempo change and 60 ms after it.
    notes = [(0, first), (.32, second)]
    x, y = stem(MODEL, notes), stem(long, notes)
    assert strength(y[round(.21*SR):round(.25*SR)]) > .001
    assert strength(x[round(.21*SR):round(.25*SR)]) == 0.
    s = score(long, notes)
    _, spans = _blocked(s.events, s.tempo_map(), long, RenderContext(SR, 60.), 0, SR,
                        {0: s.events[1].time}, held=(0,))
    assert spans[0][0][1] == spans[0][1][0] == round(.26*SR)
    for interrupted in [notes+[(.16, Note(61, .02, 0.).param(string=2, damp_strings=(1,)))],
                        [(0, first), (.34, second)]]:
        np.testing.assert_array_equal(stem(MODEL, interrupted), stem(long, interrupted))
    for bad in (True, np.nan, -.1, .251):
        with pytest.raises(ValueError, match="legato_gap"):
            replace(MODEL, legato_gap=bad)


@pytest.mark.parametrize("sr", [12000, 22050, 44100, 48000])
def test_fret_level_skips_both_transients(sr):
    i = round(.1*sr)
    n = round(.009*sr)
    x = np.exp(-5*np.arange(i+n)/sr)
    y = np.exp(-12*np.arange(i)/sr)
    stop = Stop(i, n, .7)
    stop.depart(x, sr, unloading=1., match_level=True)
    stop.arrive(y, sr, .7, level_db=-3., gate=i)
    mix = np.r_[x[:i], y]
    mix[i:i+n] += x[i:]
    assert fit_fret_level(mix, sr, .1) == pytest.approx(-3., abs=.002)


def test_steel_fret_windows_opt_in_and_short_fallback():
    base = replace(MODEL, hammer_on_db=-4.)
    tuned = replace(base, match_fret_level=True)
    assert "match_fret_level" not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    with pytest.raises(ValueError, match="match_fret_level"):
        replace(BASE, match_fret_level=True)
    with pytest.raises(ValueError, match="match_fret_level"):
        replace(base, match_fret_level=1)
    for onset, length in [(.04, .2), (.14, .04), (.14, .2)]:
        notes = [(0, Note(44, onset, .66).param(string=6)),
                 (onset, Note(45, length, .66).param(string=6, legato=True))]
        x, y = stem(base, notes), stem(tuned, notes)
        if min(onset, length) < .05:
            np.testing.assert_array_equal(x, y)
        else:
            assert fit_fret_level(y, SR, onset) == pytest.approx(-4., abs=.02)
