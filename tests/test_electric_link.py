from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Score, SingleCoilGuitar, Song, Track, place
from notes.engine import RenderContext, build_instrument
from notes.engine.mixer import _render_track
from notes.engine.steel_link import LinkedPluck, Stop

BASE = SingleCoilGuitar.flex_pick(amplified=False)
LIVE = replace(BASE, linked_stops=True)


def score(model, notes, rate=24000):
    return Song(Track("lead", model)(place(notes)), bpm=60, sample_rate=rate, loudness=None, seed=315).compile()


def stem(s):
    return _render_track(s, "lead")[1]


@pytest.mark.parametrize("rate", [16000, 24000, 44100])
@pytest.mark.parametrize("wide", [True, False])
def test_gap_and_chain(rate, wide):
    g = SingleCoilGuitar.flex_pick(amplified=False, wide=wide, wire_response=1.0, pick_return=0.24)
    model = replace(g, linked_stops=True)
    part = [
        (0, Note(57, 0.23, 0.7).param(string=3)),
        (0.25, Note(59, 0.17, 0.7).param(string=3, legato=True)),
        (0.42, Note(56, 0.25, 0.6).param(string=3, legato=True)),
    ]
    s = score(model, part, rate)
    a = stem(score(g, part, rate))
    b = stem(s)
    at = rate // 4
    np.testing.assert_array_equal(a[:, : at - rate // 25], b[:, : at - rate // 25])
    span = slice(at - rate // 500, at + rate // 500)
    assert np.linalg.norm(b[:, span]) > np.linalg.norm(a[:, span])
    assert s.events == score(g, part, rate).events
    assert np.isfinite(b).all()
    np.testing.assert_array_equal(b, stem(Score.from_json(s.to_json())))


def test_fret_response_only_changes_linked_notes():
    base = SingleCoilGuitar.dual_pick(amplified=False, linked_stops=True)
    model = replace(base, fret_response=1.)
    assert "fret_response" not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    with pytest.raises(ValueError, match="fret_response"):
        replace(model, linked_stops=False)
    with pytest.raises(ValueError, match="fret_response"):
        replace(LIVE, fret_response=.7)
    for bad in (-1., True, 1.1, np.nan, (1.,), (.4, np.nan), (0., 0., 1.)):
        with pytest.raises(ValueError, match="fret_response"):
            replace(model, fret_response=bad)
    first = Note(59, .25, .75).param(string=3)
    for second, active in [(61, True), (57, True), (59, False)]:
        part = [(0, first), (.25, Note(second, .24, .75).param(string=3, legato=True))]
        x, y = [stem(score(inst, part)) for inst in (base, model)]
        np.testing.assert_array_equal(x[:, :5900], y[:, :5900])
        assert np.isfinite(y).all() and np.array_equal(x, y) != active
        up = score(replace(model, fret_response=(1., 0.)), part)
        np.testing.assert_array_equal(stem(Score.from_json(up.to_json())), y if second > 59 else x)
    picked = [(0, first), (.25, Note(61, .24, .75).param(string=3))]
    np.testing.assert_array_equal(stem(score(base, picked)), stem(score(model, picked)))


def test_fret_gain_preserves_polarity_and_norm():
    from notes.engine.dual_pickup import fret_gains

    h = np.arange(1., 57.)
    source = (-1.)**h / h
    for ratio in (1., 2., 4.):
        for interval in (-12., -2., 1., 3., 12.):
            gain = fret_gains(source, h, ratio, interval, 1.)
            np.testing.assert_array_equal(np.sign(source), np.sign(gain))
            assert np.linalg.norm(gain) == pytest.approx(np.linalg.norm(source))


def test_polarization_transfer():
    ctx = RenderContext(24000, 60.0)
    link = Stop(6000, 180, 0.7)
    a = LinkedPluck(220.0, 57.0, 0.24, 0.7, dict(string=3, bend=0.8, bend_time=0.14), outgoing=link)
    first = LIVE.voice(a, ctx, np.random.default_rng(42))
    assert link.rms > 0 and link.previous_pitch == 57 and first[6179] == 0.0
    assert len(link.electric_modes) > 9
    b = LinkedPluck(246.94165, 59.0, 0.19, 0.7, dict(string=3, legato=True), incoming=link)
    lead, x = LIVE.voice_with_lead(b, ctx, np.random.default_rng(52))
    assert lead is None
    other = replace(link, electric_modes={k: (p, s + np.pi, r) for k, (p, s, r) in link.electric_modes.items()})
    y = LIVE.voice(replace(b, incoming=other), ctx, np.random.default_rng(52))
    assert np.linalg.norm(x - y) > 0.01 * np.linalg.norm(x)


def test_boundaries_and_compatibility():
    assert "linked_stops" not in BASE.to_spec()
    assert build_instrument(LIVE.to_spec()) == LIVE
    for g in (SingleCoilGuitar(), SingleCoilGuitar.nickel_neck(), replace(BASE, damp_replucks=False)):
        with pytest.raises(ValueError, match="linked_stops"):
            replace(g, linked_stops=True)
    a = Note(57, 0.2, 0.7).param(string=3)
    b = Note(59, 0.2, 0.7).param(string=3, legato=True)
    for first, t, second in [
        (a, 0.24, b),
        (a, 0.2, Note(59, 0.2, 0.7).param(string=3, legato=False)),
        (a, 0.2, Note(59, 0.2, 0.7).param(string=2, legato=True)),
        (a, 0.2, b.param(palm_mute=True)),
        (a.param(palm_mute=True), 0.2, b),
        (a, 0.2, a.param(legato=True)),
        (a, 0.2, b.param(damp_strings=(3,))),
    ]:
        notes = [(0, first), (t, second)]
        np.testing.assert_array_equal(stem(score(BASE, notes)), stem(score(LIVE, notes)))
