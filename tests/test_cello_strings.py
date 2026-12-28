import numpy as np
import pytest
from notes import Cello, Note, Score, Song, Track, cat
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.bow_phrase import bow_phrases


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
