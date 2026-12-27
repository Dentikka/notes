import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import Note, Piano, Song, Track, VoicedPiano
from notes.engine import RenderContext, Voice, render_score
from notes.engine.hammer import struck_string
from notes.ir import Score

ROWS = ((60, .00012, 0., 1.), (84, .00192, 8., .5))
ACCEPTED = Piano(model='hammer_damped')


def wave(inst, pitch=72, sr=44100, **params):
    v = Voice(440*2**((pitch-69)/12), pitch, .5, .65, params)
    return inst.voice(v, RenderContext(sr, 60), np.random.default_rng(42))


def test_log_stiffness_and_linear_response_with_clamped_endpoints():
    piano = replace(ACCEPTED, string_scale=[list(row) for row in ROWS])
    assert piano.string_scale == ROWS
    assert piano.string_response(48) == piano.string_response(60) == ROWS[0][1:]
    assert piano.string_response(72) == pytest.approx((.00048, 4., .75))
    assert piano.string_response(96) == piano.string_response(84) == ROWS[-1][1:]
    with pytest.raises(ValueError):
        piano.string_response(np.nan)


@pytest.mark.parametrize('rate', [8000, 22050, 44100, 48000])
def test_bypass_and_per_note_override_are_exact(rate):
    piano = replace(ACCEPTED, string_scale=ROWS)
    for pitch in (36, 60):
        np.testing.assert_array_equal(wave(piano, pitch, rate), wave(ACCEPTED, pitch, rate))
    fixed = replace(ACCEPTED, string_scale=((72, .0008, 4., .75),))
    np.testing.assert_array_equal(wave(piano, 72, rate, stiffness=.0008), wave(fixed, 72, rate))
    assert not np.array_equal(wave(piano, 72, rate), wave(ACCEPTED, 72, rate))


@pytest.mark.parametrize('inst', [ACCEPTED, VoicedPiano()])
def test_scale_roundtrip_and_pedal(inst):
    part = Note(73, .2).param(pedal=True) | Note(81, .4)
    piano = replace(inst, string_scale=ROWS, sustain=2.)
    s = Song(Track('keys', piano)(part), sample_rate=22050).compile()
    y = render_score(s).audio
    assert y.shape[1] > 22050 and np.isfinite(y).all()
    np.testing.assert_array_equal(y, render_score(Score.from_json(s.to_json())).audio)


def test_gain_does_not_change_contact_or_cancel_compensation():
    settings = dict(freq=880., n=44100, sr=44100, velocity=.75, radiation=True,
                    unison_strings=1, radiation_compensation=.7)
    a, b = {}, {}
    plain = struck_string(**settings, _audit=a)
    bright = struck_string(**settings, upper_db=6., _audit=b)
    assert a == b
    window = np.hanning(8000)
    ratio = abs(np.fft.rfft(bright[2000:10000]*window))/abs(np.fft.rfft(plain[2000:10000]*window))
    for h, db in [(1, 0.), (2, 0.), (5, 6.)]:
        at = round(880*h*len(window)/44100)
        assert 20*np.log10(ratio[at]) == pytest.approx(db, abs=.005)


def test_upper_decay_changes_slope_only_in_high_modes():
    freq = 880.
    settings = dict(freq=freq, n=44100, sr=44100, velocity=.8, radiation=True, unison_strings=1)
    first, second = [struck_string(**settings, upper_loss=v) for v in (1., .5)]

    def slope(x, harmonic):
        window = np.hanning(4410)
        t = np.arange(len(window))/44100
        band = window*np.exp(-2j*np.pi*harmonic*freq*t)
        amplitudes = [abs(band@x[i:i+len(window)]) for i in [4410, 13230]]
        return 20*np.log10(amplitudes[1]/amplitudes[0])/.2

    assert slope(first, 1) == pytest.approx(slope(second, 1), abs=.002)
    assert slope(first, 5)+10 < slope(second, 5) < 0


@pytest.mark.parametrize('bad', [None, ROWS[::-1], ROWS*2, [[60, .01, 0.]], [[60, 0., 0., 1.]],
                                  [[60, .001, True, 1.]], [[60, .001, 19, .9]], [[60, np.inf, 0., 1.]],
                                  [[60, .001, 3., -1.]], [[60, .001, 3., np.nan]]])
def test_invalid_scale(bad):
    with pytest.raises(ValueError):
        replace(ACCEPTED, string_scale=bad)


def test_wrong_model_rejected():
    with pytest.raises(ValueError, match='hammer_damped'):
        Piano(model='hammer', string_scale=ROWS)
    with pytest.raises(ValueError, match='radiation'):
        struck_string(440., 220, 44100, .8, upper_loss=.6)


def test_treble_onset_ignores_low_background_and_preserves_input():
    onset = runpy.run_path(str(Path(__file__).parents[1]/'examples'/'piano_scale.py'))['onset_sample']
    sr = 44100
    t = np.arange(2*sr)/sr
    x = .02*np.sin(2*np.pi*60*t)+.06*np.sin(2*np.pi*880*t)*(t > .25)
    original = x.copy()
    assert onset(x, 880)/sr == pytest.approx(.25, abs=.005)
    np.testing.assert_array_equal(x, original)
    with pytest.raises(ValueError):
        onset(np.zeros_like(x), 880)


def test_piano_audit_recovers_analytic_attack_and_partial_ratio():
    example = runpy.run_path(str(Path(__file__).parents[1]/'examples'/'piano_scale.py'))
    t = np.arange(44100)/44100
    wave = np.sin(2*np.pi*880*t)+.25*np.sin(2*np.pi*1763*t)
    peaks, _ = example['partials'](wave, 880)
    assert peaks[1]-peaks[0] == pytest.approx(20*np.log10(.25), abs=.2)
    for db in (-2., 0., 4.5, 12.):
        x = wave*np.interp(t, [.028, .1], [10**(db/20), 1.])
        assert example['accents'](x, wave) == pytest.approx(float(np.clip(db, 0., 9.)))


def test_voicing_audit_rejects_repeated_keys(tmp_path, monkeypatch):
    examples = Path(__file__).parents[1]/'examples'
    monkeypatch.syspath_prepend(str(examples))
    example = runpy.run_path(str(examples/'piano_scale.py'))
    piano = VoicedPiano(times=(.028, .1), anchors=(example['PianoAnchor'](72, .5, 0., [[2.], [0.]]),))
    with pytest.raises(ValueError, match='overlaps'):
        example['audit']([{'pitch': 72}], tmp_path/'metrics.json', piano=piano)
