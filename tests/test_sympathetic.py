from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from notes import CoupledPiano, Note, Piano, Song, Track, VoicedPiano
from notes.engine import RenderContext, Voice, build_instrument
from notes.engine.mixer import _render_track
from notes.engine.sympathetic import _diffuse, _ring, _spans
from notes.export.midi import write_midi
from notes.ir import Score
from notes.performance import read_midi_performance

SR = 16000
PIANO = Piano(model='hammer_damped', ring_method='blocks', sympathetic=.5, sustain=2.2)
HIT = Note(57, .15, .78)


def score(part, *, piano=PIANO, pedal=(), a4=440., start=0):
    music = Track('p', piano, sustain_pedal=pedal)(part.shift(start))
    return Song(music, bpm=60, a4=a4, seed=327, sample_rate=SR, loudness=None).compile()


def stem(s):
    return _render_track(s, 'p')[1][0].astype(float)


def difference(part, *, piano=PIANO, **params):
    return stem(score(part, piano=piano, **params))-stem(score(part, piano=replace(piano, sympathetic=0.), **params))


def peak(x):
    return np.fft.rfftfreq(len(x), 1./SR)[np.argmax(abs(np.fft.rfft(x*np.hanning(len(x)))))]


def test_stretch_moves_silent_receiver_while_a4_stays_fixed():
    source = Note(69, .18, .67)
    tuned = replace(PIANO, stretch_tuning=1.)
    np.testing.assert_array_equal(stem(score(source)), stem(score(source, piano=tuned)))
    pair = source | Note(81, 1.6, 0.)
    ref = difference(pair)
    active = difference(pair, piano=tuned)
    assert np.linalg.norm(active-ref) > .05*np.linalg.norm(ref) > 0


@pytest.mark.parametrize('piano', [PIANO, VoicedPiano(sympathetic=.4, sustain=2.2),
                                   CoupledPiano(modes=8, sympathetic=.5, ring_time=1.5)])
def test_no_self_input_or_spontaneous_sound(piano):
    assert not difference(HIT, piano=piano).any()
    assert not stem(score(Note(57, .3, 0.), pedal=[(0, 1)], piano=piano)).any()
    assert not difference(HIT | HIT.shift(.5), piano=piano).any()
    v = Voice(220., 57., .2, .75, {})
    ctx = RenderContext(SR, 60)
    np.testing.assert_array_equal(piano.voice(v, ctx, np.random.default_rng(42)),
                                  replace(piano, sympathetic=0.).voice(v, ctx, np.random.default_rng(42)))


@pytest.mark.parametrize('note,hz,a4', [(69, 440., 440.), (70, 466.164, 440.), (69, 432., 432.)])
def test_silent_hold_selects_the_receiving_string(note, hz, a4):
    x = difference(HIT | Note(note, 1.8, 0.), a4=a4)
    assert np.std(x[SR//2:SR]) > 1.e-7
    assert peak(x[SR//2:SR*3//2]) == pytest.approx(hz, abs=1.)
    assert np.std(x[2*SR:]) < np.std(x[SR//2:SR])*.005


def test_pedal_up_keeps_held_receiver_and_no_pre_echo():
    # Keep the driving key down until after pedal-up in both conditions.
    # Otherwise the pedal also extends the input to the receiving string.
    source = Note(57, .45, .78)
    part = source | Note(69, 1.9, 0.)
    held = difference(part)
    caught = difference(part, pedal=[(.06, 1.), (.35, 0.)])
    np.testing.assert_array_equal(held[:int(.06*SR)], caught[:int(.06*SR)])
    # Low bass modes take longer to damp. The held receiver wins after settling.
    sl = slice(int(1.05*SR), int(1.75*SR))
    assert np.linalg.norm(caught[sl]-held[sl]) < .02*np.linalg.norm(held[sl])
    closed = difference(source, pedal=[(0, 1.), (.35, 0.)])
    assert np.linalg.norm(closed[sl]) < .02*np.linalg.norm(held[sl])


def test_late_opening_and_track_offset():
    wet = difference(Note(57, .9, .8), start=1.5, pedal=[(1.875, 1.), (2.35, 0.)])
    assert np.std(wet[7000:12000]) > 1.e-7
    assert not wet[:6000].any()
    assert not difference(HIT, pedal=[(.8, 1.)]).any()


def test_modal_response_discriminates_sustained_pitch_and_respects_partial_lift():
    n = 2*SR
    t = np.arange(n)/SR
    on = np.sin(2*np.pi*440*t)
    off = np.sin(2*np.pi*466*t)
    def energy(x, level):
        return np.linalg.norm(_ring(x, np.zeros_like(x), [(0, n, level)], SR, 440., 6., 35.)[SR:])
    assert energy(on, 1.) > 25*energy(off, 1.)
    assert 0. < energy(on, .3) < energy(on, .75) < energy(on, 1.)


def test_control_ties_and_overlapping_keys():
    assert _spans(100, {0: .3, 51: 0.}, [(20, 42), (23, 70)], False) == [
        (0, 20, .3), (20, 70, 1.), (70, 100, 0.)]
    assert _spans(100, {}, [(40, 60)], True) == [(0, 100, 1.)]


def test_diffuse_response_is_causal_and_does_not_restart():
    n = 2*SR
    x = np.hanning(42)
    strokes = {69: [(0, np.zeros(42), 400, x)]}
    wet = _diffuse(SR, n, {0: 1.}, strokes, 1.)
    recovered = _diffuse(SR, n, {0: 1., 4000: 0., 8000: 1.}, strokes, 1.)
    assert not wet[:400].any()
    np.testing.assert_array_equal(wet[:4000], recovered[:4000])
    assert np.std(recovered[8000:]) < np.std(wet[8000:])*1e-4
    # Lifting after a completed hammer contact cannot recreate that tap.
    assert not _diffuse(SR, n, {600: 1.}, strokes, 1.).any()


def test_bank_adds_no_continuous_noise_and_diffusion_requires_pedal():
    g = replace(PIANO, resonance_diffusion=.5)
    part = HIT | Note(69, 1.2, 0.)
    np.testing.assert_array_equal(stem(score(part)), stem(score(part, piano=g)))
    assert not stem(score(Note(57, 1., 0.), pedal=[(0, 1.)], piano=g)).any()
    held = score(HIT, pedal=[(0, 1.), (1., 0.)], piano=g)
    assert np.std(difference(HIT, pedal=[(0, 1.), (1., 0.)], piano=g)) > 1e-7
    np.testing.assert_array_equal(stem(held), stem(Score.from_json(held.to_json())))


def test_isolated_wet_track_is_additive_before_master_gain():
    g = replace(PIANO, resonance_diffusion=.5)
    held = [(0., 1.), (.7, .55), (1., 0.)]
    study = HIT | Note(64, .37, .5).shift(.19)
    combined = stem(score(study, piano=g, pedal=held))
    plain = stem(score(study, piano=replace(g, sympathetic=0.), pedal=held))
    wet = stem(score(study, piano=replace(g, resonance_only=True), pedal=held))
    np.testing.assert_allclose(plain+wet, combined, atol=1e-8)
    assert 0 < np.linalg.norm(wet) < .5*np.linalg.norm(plain)
    with pytest.raises(ValueError):
        Piano(resonance_only=True)


def test_note_gate_json_and_midi(tmp_path):
    s = score(HIT | Note(69, 1.8, 0.), pedal=[(Fraction(1, 3), 1.), (1., 0.)])
    restored = Score.from_json(s.to_json())
    assert restored == s and len(restored.events) == 2
    assert build_instrument(restored.track('p').instrument) == PIANO
    np.testing.assert_array_equal(stem(s), stem(restored))
    midi = read_midi_performance(write_midi(restored, tmp_path/'s.mid'))
    assert [n.pitch for n in midi.notes] == [57]
    assert [e.value for e in midi.controls] == [127, 0]


@pytest.mark.parametrize('key, value', [('sympathetic', True), ('sympathetic', -1.), ('sympathetic', np.inf),
                                        ('resonance_time', 0.), ('resonance_time', np.nan), ('resonance_time', 9.),
                                        ('resonance_diffusion', True), ('resonance_diffusion', 1.01)])
@pytest.mark.parametrize('cls', [Piano, VoicedPiano, CoupledPiano])
def test_bad_options(cls, key, value):
    with pytest.raises(ValueError):
        cls(**{key: value})
