import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import BassGuitar, Note, Song, Track, cat
from notes.engine import RenderContext, Voice, render_score
from notes.engine.bass import STYLES
from notes.ir import Score
from scipy.signal import welch

STUDIO = BassGuitar.studio()
BRIGHT = BassGuitar.roundwound()


def play(bass=STUDIO, sr=22050, key=33, vel=0.7, duration=0.44, seed=72, **params):
    v = Voice(440.0 * 2 ** ((key - 69) / 12.0), key, duration, vel, params)
    return bass.voice(v, RenderContext(sr, 60), np.random.default_rng(seed))


def test_string_voicing_is_sparse_and_follows_the_played_wire():
    from notes.engine import build_instrument

    row = ('finger', 2, 4., -3., *([0.]*8))
    tuned = replace(STUDIO, string_voicing=[list(row)])
    assert build_instrument(tuned.to_spec()) == tuned
    assert 'string_voicing' not in STUDIO.to_spec()
    for mode, wire in [('finger', 1), ('finger', 2), ('pick', 2), ('mute', 2)]:
        args = dict(key=45, string=wire, technique=mode)
        same = np.array_equal(play(STUDIO, **args), play(tuned, **args))
        assert same == (mode != 'finger' or wire != 2)
    with pytest.raises(ValueError, match='string_voicing'):
        replace(BRIGHT, string_voicing=[row])
    for bad in ([row, row], [row[:-1]], [('mute', *row[1:])], [('finger', True, *row[2:])],
                [(*row[:-1], np.nan)], [(*row[:-1], 11)]):
        with pytest.raises(ValueError, match='string_voicing'):
            replace(STUDIO, string_voicing=bad)


def test_fit_string_voicing_pools_repeated_frets_separately():
    from notes.ears.bass_ring import fit_string_voicing

    pairs = []
    for fret in (1, 3, 5):
        phase = np.arange(16000)*2*np.pi*440*2**((43+fret-69)/12)/16000
        x = np.sin(phase)
        pairs.append(('finger', 1, fret, x+.5*np.sin(2*phase), x+.2*np.sin(2*phase)))
    rows = fit_string_voicing(pairs, 16000)
    assert rows == fit_string_voicing(pairs+pairs[:1]*4, 16000)
    assert len(rows) == 1 and rows[0][:2] == ('finger', 1) and rows[0][3] > 4.
    with pytest.raises(ValueError):
        fit_string_voicing(pairs+[('finger', 2, *pairs[0][2:])], 16000)


@pytest.mark.parametrize("bass", [STUDIO, BRIGHT])
@pytest.mark.parametrize("mode", list(STYLES))
@pytest.mark.parametrize("sr", [8000, 44100, 48000])
def test_modes_and_repeated_seeds(bass, mode, sr):
    params = dict(string=4, slide=-1.0, slide_time=0.04)
    x = play(bass, sr, technique=mode, **params)
    assert np.isfinite(x).all() and np.max(np.abs(x)) > 0.005
    np.testing.assert_array_equal(x, play(replace(bass, technique=mode), sr, **params))
    assert not np.array_equal(x, play(bass, sr, seed=73, technique=mode, **params))


@pytest.mark.parametrize("bass", [STUDIO, BRIGHT])
def test_mute_legato_and_explicit_wire(bass):
    np.testing.assert_array_equal(play(bass, string=3), play(bass))
    assert not np.array_equal(play(bass, string=4), play(bass))
    np.testing.assert_array_equal(play(bass, palm_mute=True), play(bass, technique="mute"))
    np.testing.assert_array_equal(
        play(bass, legato=True), play(replace(bass, clank=0.0, pitch_attack=0.0), legato=True)
    )
    for duration in (0.0001, 0.02):
        x = play(replace(bass, release=0.0), duration=duration, technique="thumb")
        assert np.isfinite(x).all()
    for change in (
        dict(stiffness=0.0),
        dict(pickup_position=0.21),
        dict(partial_t60_scales=[0.3]),
        dict(secondary_t60_scales=[2.0]),
        dict(pick_position=0.17),
    ):
        assert not np.array_equal(play(bass), play(bass, **change))


def test_model_keys_roundtrip_and_existing_sources():
    assert "bass_model" not in BassGuitar().to_spec()
    assert "bass_model" not in BassGuitar.articulated().to_spec()
    with pytest.raises(ValueError, match="bass_model"):
        BassGuitar(bass_model="unknown")
    for key in ("sustain", "treble_decay"):
        with pytest.raises(ValueError, match=key):
            BassGuitar.studio(**{key: 0.0})
    for bass in STUDIO, BRIGHT:
        legacy = replace(bass, bass_model="waveguide")
        np.testing.assert_array_equal(play(bass, technique="legacy"), play(legacy, technique="legacy"))
        phrase = cat(*(Note(35, 0.28, 0.7).param(string=4, technique=mode) for mode in STYLES))
        score = Song(Track("bass", bass)(phrase), bpm=99, sample_rate=16000).compile()
        rebuilt = Score.from_json(score.to_json())
        np.testing.assert_array_equal(render_score(score).audio, render_score(rebuilt).audio)


def test_touch_enriches_burst_more_than_sustain():
    def measure(vel):
        y = play(BRIGHT, 44100, vel=vel)
        f, p = welch(y[:3528], 44100, nperseg=1024)
        return p[f > 2000].sum() / p.sum(), np.linalg.norm(y[:3528]), np.linalg.norm(y[4410:13230])

    quiet, l1, s1 = measure(0.35)
    loud, l2, s2 = measure(1.0)
    assert loud > 4.0 * quiet and l2 / l1 > 1.5 * s2 / s1
    assert np.all(play(BRIGHT, vel=0.0) == 0.0)


def test_fret_impact_is_delayed_after_excitation():
    for style, lag in [("thumb", 0.005), ("pop", 0.010)]:
        hit = play(technique=style) - play(technique=style, clank=0.0)
        first = np.flatnonzero(hit)[0] / 22050.0
        assert lag < first < lag * 1.5


def test_identification_ignores_true_label_and_reuses_nominal_candidates(monkeypatch):
    functions = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "bass_technique_audit.py"))
    compare = functions["compare_studio"]
    case = dict(pitch=33, fret=0, string=3, bass=3, mode="pick", split="test")
    x = functions["render"](case, "studio", 55.0, 919 + 75)
    monkeypatch.setitem(compare.__globals__, "locate", lambda case, **opts: (x, 0, 55.0, None))
    cases = [dict(case, sha256="a"), dict(case, sha256="b", mode="finger")]
    rows = compare(cases)["notes"]
    assert [r["studio"]["predicted"] for r in rows] == ["pick", "pick"]
    assert rows[0]["studio"]["error_db"] == 0.0 and rows[1]["studio"]["error_db"] > 0.0
    assert rows[0]["studio"]["distances_db"] == rows[1]["studio"]["distances_db"]
    with pytest.raises(ValueError, match="duplicate"):
        compare(cases[:1] * 2)


@pytest.mark.parametrize(
    "param", [None, [[0.0] * 17], [[0.0] * 18] * 5, [[np.nan] * 17] * 5, [[True] * 17] * 5, [[11.0] * 17] * 5]
)
def test_bad_bass_profiles(param):
    with pytest.raises(ValueError, match="bass_profile"):
        BassGuitar.studio(bass_profile=param)


def test_bass_profile_is_frozen_per_gesture_and_survives_ir():
    assert "bass_profile" not in STUDIO.to_spec()
    table = [[0.0] * 17 for _ in STYLES]
    table[1][2] = 4.0
    table[1][10:] = [2.0, 3.0, 1.0, 2.0, 0.5, 0.4, -1.0]
    bass = BassGuitar.studio(bass_profile=table)
    table[1][2] = 1.0
    assert bass.bass_profile[1][2] == 4.0
    np.testing.assert_array_equal(play(bass, technique="finger"), play(technique="finger"))
    assert not np.array_equal(play(bass, technique="pick"), play(technique="pick"))
    phrase = Note(35, 0.5, 0.7).param(string=4, technique="pick")
    score = Song(Track("bass", bass)(phrase), bpm=99, sample_rate=16000).compile()
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


def test_profiles_require_separate_calibration_notes(monkeypatch):
    functions = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "bass_technique_audit.py"))
    fit = functions["fit_profiles"]
    cases = [dict(pitch=33 + i, fret=i, string=3, bass=3, mode="pick", split="fit", sha256=str(i)) for i in range(3)]

    def locate(case, **kw):
        f = 440 * 2 ** ((case["pitch"] - 69) / 12)
        return functions["render"](case, "studio", f, 17), 0, f, None

    monkeypatch.setitem(fit.__globals__, "locate", locate)
    p = fit(cases, steps=1)
    assert np.shape(p["profiles"]["3"]) == (5, 17)
    assert not any(p["profiles"]["3"][0])
    with pytest.raises(ValueError, match="reused"):
        functions["compare_studio"](cases, profiles=p)
    with pytest.raises(ValueError, match="three positions"):
        fit(cases[:2])
