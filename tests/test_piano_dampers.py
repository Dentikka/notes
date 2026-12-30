import json
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from notes import CoupledPiano, Note, Piano, Song, Track, Violin, VoicedPiano
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.dampers import damper_motions, graded_curves, release_curve
from notes.engine.hammer import struck_string
from notes.engine.mixer import _render_track
from notes.export.midi import write_midi
from notes.ir import Score, TrackSpec
from notes.performance import read_midi_performance

SR = 16000
PIANO = Piano(model='hammer_damped')


def test_treble_catch_delays_only_short_dry_keys_and_freezes_under_pedal():
    base = Piano.grand(damper_model="graded")
    tuned = replace(base, treble_catch=1.)
    assert 'treble_catch' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, -1., 1.1, np.nan):
        with pytest.raises(ValueError, match='treble_catch'):
            replace(base, treble_catch=bad)
    with pytest.raises(ValueError, match='treble_catch'):
        Piano.grand(treble_catch=.5)
    for key, dur, motion in [(84, .02, ()), (72, .02, ()), (89, .02, ()),
                             (84, .12, ()), (84, .02, ((0., .5), (.08, 0.)))]:
        note = Voice(440*2**((key-69)/12), key, dur, .6, {}, damper_motion=motion)
        a, b = [m.voice(note, RenderContext(SR, 90), np.random.default_rng(42)) for m in (base, tuned)]
        if key == 84 and not motion and dur < .12:
            np.testing.assert_array_equal(a[:320], b[:320])
            assert np.linalg.norm(b[1600:2400]) > np.linalg.norm(a[1600:2400])
        else:
            np.testing.assert_array_equal(a, b)

    points = ((0., 0.), (.12, 1.), (.22, 0.))
    for a, b in zip(*(graded_curves(points, 84, SR, 2., .18, treble_catch=x) for x in (0., 1.)), strict=True):
        assert np.all(np.diff(b) <= 1.e-12)
        assert b[SR//5] == pytest.approx(b[SR*13//100])
        np.testing.assert_array_equal(a[SR//2:], b[SR//2:])


def test_felt_return_accounts_for_damper_travel_without_restarting_decay():
    def curves(points, amount=1.):
        return graded_curves(points, 55, SR, 2., .18, felt_return=amount)
    held = ((0., 1.), (.2, 0.), (.3, 1.), (.5, 0.))
    for dry, old, wet in zip(curves(()), curves((), 0.), curves(held), strict=True):
        assert dry[round(.05*SR)] < old[round(.05*SR)]
        assert dry[round(.6*SR)] > old[round(.6*SR)]
        np.testing.assert_array_equal(wet[:round(.21*SR)], 1.)
        assert wet[round(.27*SR)] < 1.
        assert np.ptp(wet[round(.30*SR):round(.50*SR)]) == 0.
        assert np.all(np.diff(wet) <= 1.e-12)
        assert np.all((wet >= 0.) & (wet <= 1.))
    for y in curves(((0., 1.),)):
        np.testing.assert_array_equal(y, 1.)


def test_pedal_contact_preserves_dry_keys_and_late_damping():
    def curves(points, amount, key=58):
        return graded_curves(points, key, SR, 1.4, .18, felt_return=1., pedal_contact=amount)
    for points in ((), ((0., 1.),)):
        np.testing.assert_array_equal(curves(points, 0.), curves(points, 1.))
    for key in range(24, 89):
        for depth in (.5, 1.):
            points = ((0., depth), (.2, 0.), (.25, 1.), (.34, 0.))
            for old, new in zip(curves(points, 0., key), curves(points, 1., key), strict=True):
                assert np.all(np.diff(new) <= 1.e-12)
                assert np.all(new <= old+1.e-12)
                assert np.ptp(new[round(.25*SR):round(.34*SR)]) == 0.
                np.testing.assert_array_equal(old[round(.4*SR):], new[round(.4*SR):])
    assert curves(((0., 1.), (.2, 0.)), 1.)[0][round(.24*SR)] < curves(((0., 1.), (.2, 0.)), 0.)[0][round(.24*SR)]


def test_pedal_contact_roundtrip():
    base = Piano.grand(damper_model='graded', felt_return=1.)
    assert 'pedal_contact' not in base.to_spec()
    model = replace(base, pedal_contact=1.)
    assert build_instrument(model.to_spec()) == model
    with pytest.raises(ValueError, match='pedal_contact'):
        replace(model, felt_return=0.)
    for bad in (True, -1., 1.1, np.nan):
        with pytest.raises(ValueError, match='pedal_contact'):
            replace(base, pedal_contact=bad)
    marks = [(0, 1.), (.5, 0.)]
    a, b = [stem(score(marks, g)) for g in (base, model)]
    np.testing.assert_array_equal(a[:SR//2], b[:SR//2])
    assert np.linalg.norm(a-b) > 1e-5
    np.testing.assert_array_equal(b, stem(Score.from_json(score(marks, model).to_json())))


def test_felt_return_score_and_validation():
    source = Piano.grand(damper_model='graded')
    assert 'felt_return' not in source.to_spec()
    model = replace(source, felt_return=1.)
    assert build_instrument(model.to_spec()) == model
    for bad in (True, -1., 1.1, np.nan):
        with pytest.raises(ValueError, match='felt_return'):
            replace(source, felt_return=bad)
    with pytest.raises(ValueError, match='felt_return'):
        replace(model, damper_model='felt')
    marks = [(0, 1.), (.5, 0.)]
    original, changed = [stem(score(marks, g)) for g in (source, model)]
    up = round(.5*SR)
    np.testing.assert_allclose(original[:up], changed[:up], atol=1e-8)
    assert np.linalg.norm(original[up:up+2000]-changed[up:up+2000]) > 1e-6
    np.testing.assert_array_equal(stem(Score.from_json(score(marks, model).to_json())), changed)


def score(points, source=PIANO, phrase=None):
    if phrase is None:
        phrase = Note(69, .25, .75)
    return Song(Track('p', source, sustain_pedal=points)(phrase), tempo=[(0, 60), (1, 120)],
                loudness=None, sample_rate=SR, seed=41).compile()


def stem(s):
    return _render_track(s, 'p')[1][0]


def test_score_midi_and_dsp_use_the_same_gate_and_tempo(tmp_path):
    a = score([('1/4', 1), ('3/2', 0)])
    assert a.events[0].dur == Fraction(1, 4)
    assert a.track('p').sustain_pedal == ((Fraction(1, 4), 1.), (Fraction(3, 2), 0.))
    assert json.loads(a.to_json())['tracks'][0]['sustain_pedal'] == [['1/4', 1.], ['3/2', 0.]]
    assert Score.from_json(a.to_json()) == a
    assert 'sustain_pedal' not in score(()).track('p').to_dict()
    p = read_midi_performance(write_midi(a, tmp_path/'pedal.mid'))
    assert [(e.time, e.value) for e in p.controls if e.number == 64] == [(.25, 127), (1.25, 0)]
    assert p.notes[0].key_offset == .25 and p.notes[0].offset == 1.25
    y = stem(a)
    held = stem(score((), phrase=Note(69, 1.5, .75)))
    np.testing.assert_array_equal(y, stem(Score.from_json(a.to_json())))
    np.testing.assert_allclose(y[:SR*2], held[:SR*2], rtol=2e-6, atol=1e-8)
    assert np.std(y[SR:SR+4000]) > 1.e-6 and np.max(abs(y[SR*2:])) == 0.


def test_independent_channels_and_offset_in_score(tmp_path):
    a = Track('left', PIANO, sustain_pedal=[(0, True), (2, False)])
    b = Track('right', PIANO, sustain_pedal=[])
    song = Song(a(Note(69, .25).shift(.75)) | b(Note(71, .25).shift(.75)), bpm=60, sample_rate=SR)
    s = song.compile()
    perf = read_midi_performance(write_midi(s, tmp_path/'layers.mid'))
    assert sorted((e.channel, e.key_offset, e.offset) for e in perf.notes) == [(0, 1., 2.), (1, 1., 1.)]
    for name in ('left', 'right'):
        offset, audio, _ = _render_track(s, name)
        assert offset == round(.75*SR)
        assert bool(np.std(audio[:, SR:SR+1000]) > 0) == (name == 'left')


def test_pedal_up_does_not_close_a_repeated_key_still_down():
    p = Note(60, .2) | Note(60, .7).shift(.5) | Note(63, .3)
    s = score([(0., 1.), (.8, 0.)], phrase=p)
    curves = damper_motions(s.events, s.track('p').sustain_pedal, s.tempo_map(), 8.)
    releases = {}
    for i, e in enumerate(s.events):
        if e.time == 0:
            end = s.tempo_map().seconds(e.end)
            releases[e.pitch] = end+curves[i][-1][0]
    assert releases[60] == pytest.approx(1.1)
    assert releases[63] == pytest.approx(.8)


@pytest.mark.parametrize('felt', [False, True])
def test_catch_and_half_lift_are_passive(felt):
    def curve(points):
        return release_curve(points, 54, SR, 2., .18, felt)
    down = curve([(0., 1.), (.5, 0.)])
    half = curve([(0., .5), (.5, 0.)])
    off = curve([])
    held = curve([(0., 0.), (.085, 1.), (.5, 0.)])
    for x in (down, half, off, held):
        assert np.all(np.diff(x) <= 1.e-12) and x[0] == 1.
    np.testing.assert_allclose(held[int(.1*SR):int(.5*SR)], held[int(.1*SR)], atol=1.e-12)
    np.testing.assert_allclose(held[:int(.085*SR)], off[:int(.085*SR)], atol=1.e-12)
    assert 0 < held[int(.12*SR)] < 1.
    assert off[int(.15*SR)] < half[int(.15*SR)] < down[int(.15*SR)]
    late = curve([(0., 0.), (1.9, 1.)])
    np.testing.assert_array_equal(late, off)


@pytest.mark.parametrize('instrument', [Piano(), PIANO, Piano(model='hammer'), Piano(model='soundboard'),
                                        VoicedPiano(), CoupledPiano(modes=8, ring_time=1.5)])
def test_held_carrier_keeps_the_same_first_attack(instrument):
    source = score((), instrument)
    target = score([(0., 1.), (1.25, 0.)], instrument)
    x = stem(source)
    y = stem(target)
    np.testing.assert_allclose(x[:3800], y[:3800], atol=1.e-8)
    assert np.std(y[SR//2:SR]) > 1.e-8 and np.std(x[SR//2:SR]) == 0.
    assert build_instrument(target.track('p').instrument) == instrument


def test_felt_contact_and_undamped_key_boundary():
    g = replace(PIANO, damper_model='felt', undamped_from=93, sustain=2.)
    def note(midi, **params):
        v = Voice(440*2**((midi-69)/12), midi, .025, .81, params)
        return g.voice(v, RenderContext(SR, 60), np.random.default_rng(42))
    a = note(93)
    b = note(93, undamped=False)
    assert len(a) > len(b) and len(note(92)) == len(b)
    np.testing.assert_array_equal(a[:int(.075*SR)], b[:int(.075*SR)])
    assert np.std(a[2400:4200]) > 2*np.std(b[2400:4200])
    assert len(note(92, undamped=True)) == len(a)
    assert len(note(92, pedal=True)) == len(a)


def test_track_release_cannot_cut_another_note_or_extend_a_dead_one():
    event = Note(69, .25)
    old = score((), phrase=event)
    new = score([(.8, 1.), (1., 0.)], phrase=event)
    np.testing.assert_allclose(stem(old), stem(new), atol=1.e-8)
    s = score([(0, 1.), (3., 0.)], phrase=event | Note(72, .12).shift(.4))
    assert render_score(s).duration > 2.


@pytest.mark.parametrize('points', [[(-.1, 1)], [(1, 1), (1, 0)], [('1/0', 0.)], [(True, .4)], [(0, np.nan)],
                                    [(1, 1.01)], [(0, -1)], [(1,)], 'bad', [(0, 1), ('.1', 0), (0, 1)]])
def test_bad_points_rejected_by_dsl_and_ir(points):
    with pytest.raises(ValueError):
        score(points)
    with pytest.raises(ValueError):
        TrackSpec.from_dict({'name': 'bad', 'instrument': PIANO.to_spec(), 'sustain_pedal': points})


def test_invalid_damper_configuration_and_unsupported_instrument():
    with pytest.raises(ValueError):
        replace(PIANO, damper_model='unverified')
    with pytest.raises(ValueError):
        replace(PIANO, undamped_from=True)
    with pytest.raises(ValueError, match='sustain_pedal'):
        render_score(score([(0., 1.)], Violin()))
    with pytest.raises(ValueError, match='ring_method'):
        Piano(ring_method='blocks')


@pytest.mark.parametrize('rate, key', [(16000, 25), (22050, 61), (44100, 79), (48000, 97)])
@pytest.mark.parametrize('strings', [None, 1, 2, 3])
def test_block_ring_preserves_contact_and_modal_readout(rate, key, strings):
    kwargs = dict(radiation=True, unison_strings=strings, detune=2., radiation_compensation=.7,
                  attack_presence=.4, upper_db=3., upper_loss=.7, contact_oversample=2,
                  partial_gain_points=((.02, .75, .85), (.5, .61, .8)))
    args = (440.*2**((key-69)/12.), round(rate*.283)+19, rate, .72)
    a = struck_string(*args, **kwargs)
    b = struck_string(*args, **kwargs, ring_method='blocks')
    np.testing.assert_array_equal(a[:16], b[:16])
    assert np.linalg.norm(a-b) < 1.e-10*np.linalg.norm(a)


def test_block_path_with_rapid_repedal_and_voicing():
    g = VoicedPiano(sustain=1.5, damper_model='felt')
    motion = [(.15, 1.), (.38, 0.), (.43, .9), (.70, 0.)]
    ref = stem(score(motion, g))
    alt = stem(score(motion, replace(g, ring_method='blocks')))
    np.testing.assert_allclose(alt, ref, rtol=1.e-6, atol=1e-10)
