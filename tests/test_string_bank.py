import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from notes import AcousticGuitar, Note, Song, SpectralBank, SpectralGuide, SpectralProfile, Track
from notes.engine import RenderContext, render_score
from notes.engine.mixer import _render_voices
from notes.ir import Score


def point(pitch, level):
    return SpectralProfile(pitch=pitch, reference_hz=440*2**((pitch-69)/12),
                           ratios=(1., 2.), times=(0., .02, .7),
                           amplitudes=((0., .1, .05), (0., level, level*.4)),
                           noise_bands=((400., 800.),), noise_rms=((0., .1*level, 0.),))


def table():
    return SpectralBank(layers=((point(59, .1), point(59, .3), point(61, .2), point(63, .4)),),
                        string_numbers=((2, 3, 2, 3),))


def test_same_pitch_on_two_strings_balances_in_power_without_phase_transfer():
    bank = table()
    assert bank.profile_at(59, .5, string=2) is bank.layers[0][0]
    assert bank.profile_at(59, .5, string=3) is bank.layers[0][1]
    pool = bank.profile_at(59, .5)
    assert pool.amplitudes[1][1] == pytest.approx(np.sqrt(.05))
    assert pool.noise_rms[0][1] == pytest.approx(.1*np.sqrt(.05))
    assert bank.profile_at(59, .5, string=4) == pool
    assert replace(bank, string_mix=0.).profile_at(59, .5, string=2) == pool
    mixed = replace(bank, string_mix=.5).profile_at(59, .5, string=2)
    assert mixed.amplitudes[1][1] == pytest.approx(np.sqrt(.03))


def test_interpolation_stays_on_string_across_missing_velocity_rows():
    bank = table()
    two = replace(bank, independent_pitches=True, velocities=(.3, .7, .9),
                  layers=(*bank.layers, (point(60, .01),), (point(60, .4),)),
                  string_numbers=(*bank.string_numbers, (3,), (2,)))
    assert two.profile_at(60, .6, string=2).amplitudes[1][1] == pytest.approx(np.sqrt(.5*(.025+.16)))
    assert two.profile_at(60, .9, string=3) is two.layers[1][0]
    assert two.profile_at(48, .3, string=3) is two.layers[0][1]


@pytest.mark.parametrize('bad', [None, [[1]], [[2, 2, 2, 3]], [[0, 3, 2, 3]], [[2, True, 2, 3]],
                                 [[2, 3, 7, 3]], [[2, 2.5, 2, 3]], [], [[2, 3, 2, 3], [1]]])
def test_bad_axes_rejected(bad):
    with pytest.raises(ValueError):
        replace(table(), string_numbers=bad)


def test_illegal_note_string_and_mix_rejected():
    with pytest.raises(ValueError):
        table().profile_at(59, .6, string='2')
    for bad in [True, float('nan'), -.1, 1.1]:
        with pytest.raises(ValueError):
            replace(table(), string_mix=bad)
    with pytest.raises(ValueError):
        AcousticGuitar(damp_replucks=1)


@pytest.mark.parametrize('instrument', [replace(table(), damp_replucks=True), AcousticGuitar(damp_replucks=True)])
def test_cross_fret_repick_stops_only_its_predecessor(instrument):
    a = Note(59, .9).param(string=3)
    b = Note(60, .2).param(string=3).shift(.35)
    c = Note(59, .9).param(string=2)
    s = Song(Track('g', instrument)(a | b | c), bpm=60, sample_rate=22050).compile()
    ctx = RenderContext(22050, 60)

    def wave(events, inst=instrument):
        return _render_voices(inst, events, s.tempo_map(), ctx, ctx.sr, 'g')

    old = wave(s.events, replace(instrument, damp_replucks=False))
    result = wave(s.events)
    np.testing.assert_array_equal(result[:ctx.samples(.34)], old[:ctx.samples(.34)])
    assert np.linalg.norm(old-result) > .01
    # Keep the original duplicate index of the unison on the other string.
    silent = [replace(e, vel=0.) if e.time == 0 and e.param('string') == 3 else e for e in s.events]
    np.testing.assert_array_equal(result[ctx.samples(.35):], wave(silent)[ctx.samples(.35):])
    assert np.linalg.norm(result[ctx.samples(.8):]) > .01


def test_silent_bank_routes_explicit_strings_inside_track_and_survives_ir():
    def score(string):
        part = Note(59, .6).param(string=string)
        carrier = AcousticGuitar(fretting=False, damp_replucks=True)
        return Song(Track('g', carrier, fx=(SpectralGuide(bank=table()),))(part),
                    bpm=60, sample_rate=22050, loudness=None).compile()

    a, b = score(2), score(3)
    x = render_score(a).audio
    assert np.isfinite(x).all() and not np.array_equal(x, render_score(b).audio)
    np.testing.assert_array_equal(x, render_score(Score.from_json(a.to_json())).audio)


def test_fretboard_audit_does_not_count_another_attack_as_sustain():
    audit = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'fretboard_audit.py'))
    sr = audit['SR']
    wave = np.zeros(3*sr)
    row = {'pitch': 57}
    assert audit['select'](wave, row) is None
    for onset in (.3, .92, 2.45):
        i = round(sr*onset)
        t = np.arange(len(wave)-i)/sr
        wave[i:] += np.exp(-6*t)*np.sin(2*np.pi*220*t)+.2*np.exp(-30*t)*np.sin(2*np.pi*2200*t)
    row = {'pitch': 57}
    selection = audit['select'](wave, row)
    assert len(selection) == sr
    assert row['start']/sr == pytest.approx(.92, abs=.01)


def test_fretboard_pair_score_distinguishes_swapped_strings():
    audit = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'fretboard_audit.py'))
    rows = []
    for string, value in [(3, -3.), (2, -15.)]:
        correct, wrong = dict(shape=[0., value]), dict(shape=[0., -18.-value])
        rows.append(dict(string=string, pitch=59, reference=correct, plain=wrong,
                         pooled=wrong, pooled_osc=wrong, conditioned_osc=correct, conditioned=correct))
    result, = audit['pairs'](rows)
    assert result['strings'] == [2, 3]
    assert result['conditioned']['mae'] == 0
    assert result['pooled']['mae'] == 12
    assert result['conditioned']['signed_match'] > 0 > result['pooled']['signed_match']


def test_short_fretboard_check_removes_tuning_cue_and_excludes_late_metrics():
    example = runpy.run_path(str(Path(__file__).parents[1]/'tools'/'fretboard_audit.py'))
    sr = example['SR']
    wave = np.sin(2*np.pi*248*np.arange(round(.6*sr))/sr)
    rows = []
    for string, hz in [(2, 247.), (3, 248.)]:
        row = dict(string=string, pitch=59, hz=hz)
        example['compare'](wave, row, replace(table(), release=.08), None, equal_temperament=True)
        assert row['synth_hz'] == pytest.approx(440*2**(-10/12))
        assert 'ring' not in row['conditioned']
        rows.append(row)
    assert rows[0]['pooled_osc']['shape'] == rows[1]['pooled_osc']['shape']
    assert rows[0]['conditioned_osc']['shape'] != rows[1]['conditioned_osc']['shape']
