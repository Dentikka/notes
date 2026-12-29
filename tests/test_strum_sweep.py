from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from notes import Song, SteelGuitar, Track, strum
from notes.ears.string_onsets import detect_strum
from notes.ears.strum import fit_strum, fit_strum_clock, fit_strum_style
from notes.engine import RenderContext, Voice, render_score
from notes.engine.steel_sweep import response
from notes.ir import Score

SHAPE = (None, 3, 2, None, 1, 0)


def chord(form=SHAPE, **options):
    phrase = strum(form, dur=1, vel=0.63, **options)
    return Song(Track("g", SteelGuitar.concert())(phrase), bpm=110, sample_rate=16000).compile()


def line(score):
    return sorted(score.events, key=lambda e: e.time)


def test_default_strum_preserves_timing_and_params():
    a = chord()
    b = chord(stroke="even", spread=Fraction(1, 16))
    assert a.to_json() == b.to_json()
    assert [e.time * 64 for e in line(a)] == [0, 1, 3, 4]
    assert all(dict(e.params) == dict(string=s) for e, s in zip(line(a), (5, 4, 2, 1), strict=True))


@pytest.mark.parametrize("direction", ["up", "down"])
def test_strum_direction_and_replay(direction):
    form = (None, None, None, 2, 3, 1)
    sr = 24000
    t = np.arange(sr)/sr
    signal = np.zeros_like(t)
    keys = [57, 62, 65] if direction == "down" else [65, 62, 57]
    for k, onset in zip(keys, [.084, .146, .231], strict=True):
        age = np.maximum(0., t-onset)
        phase = 2*np.pi*440*2**((k-69)/12)*age
        signal += (np.sin(phase)+.35*np.sin(2*phase))*np.exp(-2.*age)
    result = detect_strum(signal, sr, form)
    assert result.direction == direction
    assert result == detect_strum(-signal*.125, sr, form)
    assert abs(result.contacts_ms[-1][1]-147) < 10
    with pytest.raises(ValueError, match="ambiguous"):
        result.options(110, min_margin=result.margin+1)
    events = line(chord(form, stroke="brush", **result.options(110)))
    assert [(e.param("string"), e.time*60000/110) for e in events] == list(result.contacts_ms)
    assert all(e.end == 1 for e in events)


def test_strum_contact_validation():
    for offsets in ([], [0, .1], [0, .1, .1, .2], [0, .2, .4, 1], [.1, .2, .3, .4]):
        with pytest.raises(ValueError, match="contact_offsets"):
            chord(contact_offsets=offsets)
    with pytest.raises(ValueError, match="contact_offsets"):
        chord(contact_offsets=[0, .1, .2, .3], spread=.3)
    for bad in (np.zeros(24000), np.ones(10), np.full(24000, np.nan)):
        with pytest.raises(ValueError):
            detect_strum(bad, 24000, SHAPE)


@pytest.mark.parametrize("direction", ["up", "down"])
def test_contact_clock_recovers_skipped_gaps_and_local_tempo(direction):
    rows = line(chord(stroke="brush", direction=direction, spread=Fraction(11, 40), sweep_curve=-.3))
    contacts = [(e.param("string"), 1.+float(e.time)*60/110) for e in rows]
    clock = fit_strum_clock([contacts, contacts, [(w, t*2) for w, t in contacts]])
    assert clock.direction == direction and clock.curve == -.3
    assert clock.gap_ms == 37.5
    events = line(chord(stroke="brush", **clock.options(SHAPE, 110)))
    assert [r.time for r in rows] == [r.time for r in events]
    assert clock.options(SHAPE, 55)["spread"] == Fraction(11, 80)


def test_contact_clock_rejects_reversals_and_invalid_durations():
    up = [(1, 0.), (2, .04), (3, .1)]
    for bad in ([], [up[:2]], [up, [(3, 0.), (2, .04), (1, .1)]],
                [[(2, 0.), (1, .1), (3, .2)]], [[(1, 0.), (2, .1), (3, .1)]],
                [[(1, 0.), (2, .1), (3, np.nan)]]):
        with pytest.raises(ValueError):
            fit_strum_clock(bad)
    with pytest.raises(ValueError, match="sweep_curve"):
        chord(sweep_curve=1.1)


@pytest.mark.parametrize("direction", ["up", "down"])
def test_stroke_pressure_is_centered_in_travel_order(direction):
    a = line(chord(stroke="brush", direction=direction))
    b = line(chord(stroke="brush", direction=direction, accent_db=6.))
    delta = [y.param("source_gain_db")-x.param("source_gain_db") for x, y in zip(a, b, strict=True)]
    assert sum(delta) == pytest.approx(0.)
    assert delta[-1]-delta[0] == pytest.approx(6.)
    assert [x.time for x in a] == [x.time for x in b]
    for bad in (True, 19, np.nan):
        with pytest.raises(ValueError, match="accent_db"):
            chord(accent_db=bad)


def test_sweep_fit_and_absolute_width():
    sr = 24000
    phrase = strum(SHAPE, 2, stroke="brush", spread=Fraction(3, 8), accent_db=5., vel=.63)
    song = Song(Track("ref", SteelGuitar.concert())(phrase), bpm=100, sample_rate=sr, loudness=None)
    signal = song.render().audio[0]
    fit = fit_strum(signal, sr, SHAPE)
    assert fit.error_db < fit.baseline_db
    assert fit.spread_ms >= 100
    assert fit.spread(80)*60/80 == fit.spread(120)*60/120
    with pytest.raises(ValueError, match="silent"):
        fit_strum(signal*0., sr, SHAPE)
    with pytest.raises(ValueError):
        fit_strum(signal, sr, (None, None, None, None, None, 0))


def test_shared_strum_style_crosses_chord_shapes():
    cases = []
    for form in ((None, 3, 2, 0, 1, 0), (0, 2, 2, 0, 0, 0), (None, None, 0, 2, 3, 2)):
        span = sum(x is not None for x in form)-1
        phrase = strum(form, 3, vel=.63, stroke="brush", spread=Fraction(span, 10), sweep_curve=.5, accent_db=-6.)
        song = Song(Track("ref", SteelGuitar.concert())(phrase), bpm=100, sample_rate=24000, loudness=None)
        cases.append((form, .63, song.render().audio[0]))
    style = fit_strum_style(cases, 24000)
    assert style.error_db < style.baseline_db
    assert style.clock.strokes == 3
    config = style.options(SHAPE, 100)
    assert config["spread"] == Fraction(str(style.clock.gap_ms))*4/600
    assert line(chord(**config))[-1].time == config["spread"]
    with pytest.raises(ValueError, match="three different"):
        fit_strum_style(cases[:1], 24000)


@pytest.mark.parametrize("stroke", ["brush", "quick"])
@pytest.mark.parametrize("direction", ["up", "down"])
def test_sweep_has_a_shared_end_and_respects_skipped_strings(stroke, direction):
    config = dict(spread=Fraction(1, 7), stroke=stroke, direction=direction)
    score = chord(**config)
    events = line(score)
    assert events[0].time == 0 and events[-1].time == Fraction(1, 7)
    assert all(e.end == 1 and e.vel == 0.63 for e in events)
    assert sum(e.param("source_gain_db") for e in events) == pytest.approx(0.0)
    assert all(e.param("strum_touch") == f"{stroke}_{direction}" for e in events)
    full = line(chord((None, 3, 2, 0, 1, 0), **config))
    assert [e.time for e in events] == [e.time for e in full if e.param("string") != 3]
    assert [e.param("string") for e in events] == ([5, 4, 2, 1] if direction == "down" else [1, 2, 4, 5])
    dt = np.diff([e.time for e in full])
    assert (dt[0] > dt[-1]) == (direction == "down")
    a = render_score(score).audio
    assert np.isfinite(a).all() and np.max(abs(a)) > 0.01
    np.testing.assert_array_equal(a, render_score(Score.from_json(score.to_json())).audio)


def test_default_speed_and_one_string():
    for direction in ["up", "down"]:
        assert (
            line(chord(stroke="quick", direction=direction))[-1].time
            < line(chord(stroke="brush", direction=direction))[-1].time
        )
    options = (None, None, None, 0, None, None)
    assert line(chord(options, stroke="quick")) == line(chord(options))
    with pytest.raises(ValueError, match="stroke"):
        chord(stroke="other")
    with pytest.raises(ValueError, match="strum_touch"):
        response(np.zeros(50), 44100, "other")


def test_soft_sweep_keeps_sustain_and_unstrummed_plucks():
    sr = 24000
    ctx = RenderContext(sr, 100)
    normal = SteelGuitar.concert()
    soft = SteelGuitar.concert(strum_softness=1.)
    assert "strum_softness" not in normal.to_spec()
    for bad in (True, np.nan, -.1, 1.01):
        with pytest.raises(ValueError, match="strum_softness"):
            SteelGuitar.concert(strum_softness=bad)

    def play(instrument, **params):
        return instrument.voice(Voice(110., 45, .8, .63, dict(string=5, **params)), ctx, np.random.default_rng(42))

    np.testing.assert_array_equal(play(normal), play(soft))
    for touch in ("brush_up", "brush_down"):
        a, b = [play(model, strum_touch=touch) for model in (normal, soft)]
        np.testing.assert_array_equal(a[sr//5:], b[sr//5:])
        assert not np.array_equal(a[:sr//10], b[:sr//10])


def test_response_commutes_with_gate_length_before_note_off():
    model = SteelGuitar.concert()
    ctx = RenderContext(16000, 100)
    for touch in ("brush_down", "brush_up", "quick_down", "quick_up"):

        def pick(duration, params):
            v = Voice(110.0, 45, duration, 0.63, dict(string=5, **params))
            return model.voice(v, ctx, np.random.default_rng(411))

        full = pick(1.0, {})
        onset = pick(0.7, dict(strum_touch=touch))
        np.testing.assert_array_equal(response(full, ctx.sr, touch)[:9600], onset[:9600])


def test_candidate_grips_and_signal_validation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import strum_audit as tool

    for root, s in enumerate(tool.names):
        for suffix, third in [("", 4), ("m", 3)]:
            candidates = list(tool.grips(s + suffix))
            assert candidates
            for frets, pitches in candidates:
                assert len(frets) == 6 and set((pitches - root) % 12) == {0, third, 7}
    with pytest.raises(ValueError, match="duplicate"):
        tool.evaluate([dict(sha256="a")] * 2, "fit", 981, 1)
    with pytest.raises(ValueError, match="short"):
        tool.analyse(np.zeros(200))
