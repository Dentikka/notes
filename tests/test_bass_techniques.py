import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import BassGuitar, Note, Song, Track, cat
from notes.engine import RenderContext, Voice, render_score
from notes.engine.bass import STYLES, length_ratio
from notes.engine.mixer import _render_voices
from notes.engine.string_model import _shape_excitation
from notes.ir import Score

BASS = BassGuitar.articulated()


def voice(inst=BASS, sr=22050, pitch=33, duration=.65, **params):
    v = Voice(440*2**((pitch-69)/12), pitch, duration, .72, params)
    return inst.voice(v, RenderContext(sr, 60), np.random.default_rng(42))


def test_contact_smoothing_has_designed_width_and_retains_phase():
    x = np.random.default_rng(3).normal(size=511)
    assert _shape_excitation(x, ()) is x
    assert _shape_excitation(x, (), contact_width=.04, contact_edge=1.) is x
    actual = _shape_excitation(x, (1., 1.2), contact_width=.04, contact_edge=.15)
    target = np.fft.rfft(x)*(.15+.85*np.exp(-.5*(np.pi*.04*np.arange(256))**2))
    target[2] *= 1.2
    np.testing.assert_allclose(np.fft.rfft(actual), target, atol=1e-12)


@pytest.mark.parametrize('rate', [8000, 22050, 44100, 48000])
@pytest.mark.parametrize('technique', list(STYLES))
def test_constructor_vs_per_note_and_legacy_bypass(technique, rate):
    params = dict(string=4, slide=-1., slide_time=.08)
    note = voice(sr=rate, technique=technique, **params)
    assert np.isfinite(note).all() and np.max(abs(note)) > .01
    np.testing.assert_array_equal(note, voice(replace(BASS, technique=technique), rate, **params))
    baseline = BassGuitar()
    np.testing.assert_array_equal(voice(baseline, rate), voice(replace(baseline, technique=technique),
                                                               rate, technique='legacy'))


def test_fret_and_string_change_timbre_without_changing_note_length():
    assert length_ratio(33, 3) == 1.
    assert length_ratio(40, 4) == .5
    assert length_ratio(43, None) == 1.
    a, b = voice(string=4), voice(string=3)
    assert len(a) == len(b) and not np.array_equal(a, b)
    np.testing.assert_array_equal(b, voice())
    np.testing.assert_array_equal(voice(palm_mute=True), voice(technique='mute'))
    for mode in STYLES:
        a = voice(technique=mode, legato=True)
        b = voice(replace(BASS, pitch_attack=0., clank=0.), technique=mode, legato=True)
        np.testing.assert_array_equal(a, b)


def test_technique_survives_ir_and_notes_keep_their_own_string():
    phrase = cat(*(Note(38, .4, .6).param(technique=m, string=3) for m in STYLES))
    score = Song(Track('bass', BASS)(phrase), sample_rate=16000, bpm=60).compile()
    restored = Score.from_json(score.to_json())
    assert [e.param('technique') for e in restored.events] == list(STYLES)
    np.testing.assert_array_equal(render_score(score).audio, render_score(restored).audio)
    score = Song(Track('bass', BASS)(Note(33, 1.).param(string=3) |
                                    Note(35, .2).param(string=3).shift(.5)), sample_rate=16000, bpm=60).compile()
    ctx = RenderContext(16000, 60)
    x = _render_voices(BASS, score.events, score.tempo_map(), ctx, 16000, 'bass')
    y = _render_voices(BASS, score.events[1:], score.tempo_map(), ctx, 16000, 'bass')
    np.testing.assert_array_equal(x[8000:], y[8000:])


@pytest.mark.parametrize('bad', [True, 0, 5, 1., 'E', 1])
def test_bad_bass_string_or_unplayable_fret_rejected(bad):
    with pytest.raises(ValueError, match='string'):
        voice(string=bad)


def test_unknown_techniques_rejected_even_on_muted_notes():
    for value in (True, 'bow', None, ['pick']):
        with pytest.raises(ValueError, match='technique'):
            voice(technique=value, palm_mute=True)
        with pytest.raises(ValueError, match='technique'):
            BassGuitar(technique=value)


def test_technique_comparison_recognizes_swapped_styles_and_ignores_missing_partners():
    audit = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'bass_technique_audit.py'))
    cases = []
    for mode, value in [('finger', -20.), ('pick', -10.)]:
        correct = dict(equal_pitch=[value])
        swapped = dict(equal_pitch=[-30.-value])
        cases.append(dict(mode=mode, bass=2, string=2, fret=3, signature=[value],
                          legacy=swapped, common=dict(equal_pitch=[-20.]), articulated=correct))
    result, = audit['pairs'](cases)
    assert result['articulated']['dot'] > 0 > result['legacy']['dot']
    assert result['articulated']['error'] == result['common']['dot'] == 0.
    cases[0]['string'] = 1
    assert list(audit['pairs'](cases)) == []


def test_audit_supports_weak_fundamental_and_denies_an_off_key_attack():
    audit = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'bass_technique_audit.py'))
    t = np.arange(44100)/44100
    x = sum(np.sin(2*np.pi*55*k*t) for k in (2, 3, 5))
    assert audit['tuning'](x, 55) == pytest.approx(55., abs=.05)
    assert audit['tuning'](x, 61.74) is None


def test_reference_preset_separates_pick_and_finger_in_the_attack_band():
    from scipy.signal import welch

    def share(mode):
        x = voice(sr=44100, pitch=33, technique=mode, string=3)
        f, p = welch(x[:3528], fs=44100, nperseg=1024)
        return p[f > 2000].sum()/p.sum()

    assert share('finger') < share('pick') < share('pop')


def test_contact_override_is_open_length_and_clank_can_be_silenced():
    params = dict(technique='thumb', string=4)
    x = voice(**params, clank=0.)
    np.testing.assert_array_equal(x, voice(replace(BASS, clank=0.), **params))
    np.testing.assert_array_equal(x, voice(**params, clank=0., pick_position=.115*STYLES['thumb'].position))
    assert not np.array_equal(x, voice(**params, clank=0., pick_position=.28))
    for bad in [True, -1., 0., .9, np.inf, np.nan]:
        with pytest.raises(ValueError, match='pick_position'):
            voice(**params, pick_position=bad)
    with pytest.raises(ValueError, match='clank'):
        voice(**params, clank=np.nan)


def test_retry_skips_false_pre_attack_only_after_pitch_failure(monkeypatch):
    audit = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'bass_technique_audit.py'))
    sr = audit['SR']
    wave = np.zeros(3*sr)
    t = np.arange(sr)/sr
    wave[:sr] = .15*np.sin(2*np.pi*290*t)
    wave[sr:] = np.sin(2*np.pi*110*np.arange(2*sr)/sr)
    locate = audit['locate']
    monkeypatch.setitem(locate.__globals__, 'read', lambda case, **opts: audit['align'](wave, **opts))
    assert locate({'pitch': 45})[2] is None
    _, at, hz, previous = locate({'pitch': 45}, retry_onset=True)
    # One sinusoid resolves to the closest bin of the 65536-point spectrum.
    expected = pytest.approx(110., abs=sr/65536/2)
    assert previous == 0 and at/sr == pytest.approx(1., abs=.005) and hz == expected
    # A softer but correct first note must not be replaced by a louder one.
    wave[:sr] = .15*np.sin(2*np.pi*110*t)
    _, at, hz, previous = locate({'pitch': 45}, retry_onset=True)
    assert at == 0 and previous is None and hz == expected
