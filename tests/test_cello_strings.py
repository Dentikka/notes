import numpy as np
import pytest
from notes import Cello, Note, Score, Song, Track, cat
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.bow_phrase import bow_phrases


def test_response_crosses_strings_at_one_pitch_in_db():
    from notes.engine.cello_contact import response_path

    tables = {"D": ((57., .65, -6., 4.),), "A": ((57., .65, 6.),)}
    v = Voice(220., 57, 1., .65, {"bow_points": ((.4, 0., .65), (.6, 0., .65)),
                                   "_cello_strings": ("D", "auto")})
    t = np.linspace(0., 1., 501)
    pitches = 57.+.1*np.sin(10*np.pi*t)
    db = 20*np.log10(response_path(v, "neutral", tables, (), t, pitches, np.full_like(t, .65)))
    np.testing.assert_allclose(db[[0, 250, 500]], [[-6., 4.], [0., 2.], [6., 0.]], atol=1e-10)
    assert abs(np.diff(db[:, 0])).max() < .19
    # A single-row table fades to zero four semitones outside the key.
    # Pitch wander affects that fade, but must never reselect a string.
    level = 6.*(1.-abs(pitches-57.)/4.)
    np.testing.assert_allclose(db[:200, 0], -level[:200])
    np.testing.assert_allclose(db[301:, 0], level[301:])


def test_string_tables_replace_colour_and_survive_score_roundtrip():
    rows = ((60, .65, -8., 7.),)
    tables = {"D": rows, "A": ((60, .65, 4., -3.),)}
    source = Cello.arco(string_responses=tables, cello_string="D")
    assert build_instrument(source.to_spec()) == source
    assert 'string_responses' not in Cello.arco().to_spec()
    ctx = RenderContext(24000, 90)
    def play(inst, **params):
        return inst.voice(Voice(261.63, 60, .5, .65, params), ctx, np.random.default_rng(42))
    np.testing.assert_array_equal(play(source), play(Cello.arco(bow_response=rows)))
    np.testing.assert_array_equal(play(source, cello_string="G"), play(Cello.arco(cello_string="G")))
    override = play(Cello.arco(cello_string="D"), bow_response=rows)
    np.testing.assert_array_equal(play(source, bow_response=rows), override)
    a = Note(60, .5)
    score = Song(Track("part", source)(cat(a, a.param(cello_string="A"), a).slur("solo")),
                 bpm=60, seed=71, sample_rate=16000, loudness=None).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)
    for bad in ({"E": rows}, {"D": ()}, [("A", rows)]*2, {"A": ((52., .6, 1.),)}):
        with pytest.raises(ValueError):
            Cello(string_responses=bad)


def tone(name, key=60):
    inst = Cello.stopped(cello_string=name)
    voice = Voice(440.0 * 2 ** ((key - 69) / 12), key, 0.64, 0.65, {})
    return inst.voice(voice, RenderContext(24000, 90), np.random.default_rng(42))


def test_select_string_without_changing_written_pitch():
    assert "cello_string" not in Cello.stopped().to_spec()
    source = Cello.chamber(cello_string="D")
    assert build_instrument(source.to_spec()) == source
    a, d = tone("A"), tone("D")
    np.testing.assert_array_equal(tone("auto"), a)
    np.testing.assert_array_equal(tone("auto", 56), tone("D", 56))
    assert np.linalg.norm(d - a) > 0.03 * np.linalg.norm(a)
    assert abs(20 * np.log10(np.linalg.norm(d) / np.linalg.norm(a))) < 0.5
    with pytest.raises(ValueError, match="cello_string"):
        tone("A", 56)
    with pytest.raises(ValueError, match="cello_string"):
        tone("E")


@pytest.mark.parametrize("amount", [0., 1.])
def test_relative_auto_preserves_base_response_across_registers(amount):
    from dataclasses import replace

    ctx = RenderContext(24000, 90)
    base = Cello.stopped()
    assert "relative_strings" not in base.to_spec()
    with pytest.raises(ValueError, match="relative_strings"):
        replace(base, relative_strings=1)
    source = replace(base, relative_strings=True, position_colour=amount)
    assert build_instrument(source.to_spec()) == source
    for key, wire in [(39, "C"), (46, "G"), (56, "D"), (57, "A"), (69, "A")]:
        voice = Voice(440. * 2**((key-69)/12), key, .64, .65, {})
        original = tone("neutral", key)
        for choice in ("auto", wire, "neutral"):
            result = replace(source, cello_string=choice).voice(voice, ctx, np.random.default_rng(42))
            np.testing.assert_array_equal(result, original)


def test_relative_fingering_keeps_partial_ratios_and_slur_timing():
    from notes.engine.cello_contact import string_gains

    grid = np.linspace(0., 1., 501)
    voice = Voice(220., 57, 1., .6, {"bow_points": ((.4, 0., .6), (.6, 3., .8)),
                                    "_cello_strings": ("D", "G")})
    relative = string_gains(voice, "neutral", grid, 1., relative=True)
    for k in (1, 3, 7, 16):
        x = relative(k)
        for idx, key, vel, wire in [(0, 57, .6, "D"), (-1, 60, .8, "G")]:
            single = Voice(440.*2**((key-69)/12), key, 1., vel, {})
            target = string_gains(single, wire, grid, 1.)(k)
            default = string_gains(single, "auto", grid, 1.)(k)
            assert x[idx] == pytest.approx(target/default)
        assert np.all(x[grid < .4] == x[0]) and np.all(x[grid > .6] == x[-1])
        assert x[250] == pytest.approx((x[0]+x[-1])/2)


def test_position_colour_only_changes_selected_strings():
    from dataclasses import replace

    ctx = RenderContext(24000, 90)
    base = Cello.stopped()
    assert "position_colour" not in base.to_spec()
    for bad in (-1., True, np.inf, 1.1):
        with pytest.raises(ValueError, match="position_colour"):
            replace(base, position_colour=bad)
    for wire, key in (("neutral", 60), ("G", 60), ("auto", 67), ("A", 76)):
        model = replace(base, cello_string=wire, position_colour=1.)
        assert build_instrument(model.to_spec()) == model
        note = Voice(440. * 2**((key-69)/12), key, .64, .65, {})
        x = model.voice(note, ctx, np.random.default_rng(42))
        y = tone(wire, key)
        assert np.isfinite(x).all()
        assert np.array_equal(x, y) == (wire == "neutral" or key >= 76)
        assert abs(20*np.log10(np.linalg.norm(x)/np.linalg.norm(y))) < .5


@pytest.mark.parametrize("amount", [0., 1.])
@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("model", [Cello.stopped, Cello.chamber])
def test_one_bow_changes_string_and_returns_to_default(model, amount, relative):
    a = Note(60, 0.5)
    line = cat(a, a.param(cello_string="A").rebow(), a).slur("solo")
    inst = model(cello_string="D", vibrato=0.093, bow_onset=1.0, bow_release=1.0, position_colour=amount,
                 relative_strings=relative)
    score = Song(Track("part", inst)(line), bpm=60, seed=71, sample_rate=16000, loudness=None).compile()
    (single,) = bow_phrases(score.events_of("part"), score.tempo_map(), cello_fingerings=True)
    assert single.param("_cello_strings") == (None, "A", "A", None)
    assert len(single.param("_bow_turns")) == 1
    x = render_score(score).audio
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x, render_score(Score.from_json(score.to_json())).audio)
    other = Song(
        Track("part", inst)(cat(a, a.rebow(), a).slur("solo")), bpm=60, seed=71, sample_rate=16000, loudness=None
    )
    y = render_score(other.compile()).audio
    np.testing.assert_allclose(x[:, :6800], y[:, :6800], atol=1.0e-7)
    assert np.linalg.norm(x[:, 9000:15000] - y[:, 9000:15000]) > 1.0e-4
    np.testing.assert_allclose(x[:, 18000:], y[:, 18000:], atol=1.0e-7)
