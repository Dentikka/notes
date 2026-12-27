from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from notes import Note, Score, Song, SteelGuitar, Track, place, strum
from notes.ears import pick_gesture
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.mixer import _render_track, _render_voices
from notes.export.midi import write_midi

SR = 24000
CTX = RenderContext(sr=SR, bpm=60.)
PICK = SteelGuitar(attack='prepared')


def take(*, g=PICK, sr=SR, vel=.72, dur=.22, seed=131, **params):
    v = Voice(220., 57., dur, vel, {'string': 3, **params})
    return g.voice_with_lead(v, RenderContext(sr, 60.), np.random.default_rng(seed))


def sequence(start=1, **params):
    note = Note(57, 1, .72).param(string=3, **params)
    return Song(Track('pick', PICK)(place([(start, note)])), sample_rate=SR, bpm=60,
                seed=96, loudness=None).compile()


def track(score):
    return _render_voices(PICK, score.events, score.tempo_map(), CTX, SR*4, 'pick')


@pytest.mark.parametrize('rate', [8000, 11025, 22050, 44100, 48000, 96000])
def test_preparation_level_and_clock(rate):
    x, y = take(sr=rate, pick_lead=.031, pick_level_db=-24)
    assert len(x) == round(rate*.031)
    assert len(y) == round(rate*.22)+round(rate*.09)
    assert x[0] == x[-1] == 0
    assert np.isfinite(y).all()
    rms = np.sqrt(np.mean(x*x)/np.mean(y[:round(.1*rate)]**2))
    assert 20*np.log10(rms) == pytest.approx(-24)
    # Changing the preparation must never alter oscillator phase, time or velocity.
    for lead in [0., .00001, .045]:
        np.testing.assert_array_equal(y, take(sr=rate, pick_lead=lead)[1])


def test_legacy_and_gate_seed():
    assert 'attack' not in SteelGuitar().to_spec()
    assert take(g=SteelGuitar())[0] is None
    assert build_instrument(PICK.to_spec()) == PICK
    for vel in [.35, .63, .90]:
        head, y = take(vel=vel)
        assert 0 < len(head) <= round(SR*PICK.lead_time())
        lead, longer = take(vel=vel, dur=.71)
        np.testing.assert_array_equal(head, lead)
        np.testing.assert_array_equal(y[:4000], longer[:4000])
    assert take(legato=True)[0] is None
    assert take(g=replace(PICK, contact=0.))[0] is None
    assert take(vel=0.)[0] is None
    assert take(pick_lead=0.)[0] is None
    assert not np.any(take(g=replace(PICK, level=0.), pick_level_db=-23., pick_lead=.025)[0])


def test_time_zero_clips_left_without_wrapping():
    for t in (0, Fraction(1, 200), 1):
        a = sequence(t, pick_lead=.04)
        b = sequence(t, pick_lead=0.)
        x, y = track(a), track(b)
        start = round(t*SR)
        np.testing.assert_array_equal(x[start:], y[start:])
        assert x[0] == 0 and not x[-1000:].any()
        if start:
            assert x[:start].any() and not y[:start].any()
        offset, stem, _ = _render_track(a, 'pick')
        assert offset == max(0, start-round(PICK.lead_time()*SR))
        if start:
            assert stem[:, :start-offset].any()


def test_clip_and_expression_gain_apply_to_contact():
    x = track(sequence(pick_lead=.035))
    y = track(sequence(pick_lead=.035, source_gain_db=-6., expression_points=((0., .4), (.05, 1.))))
    np.testing.assert_allclose(y[:SR], x[:SR]*.4*10**(-6/20.), atol=1e-14)
    np.testing.assert_allclose(y[SR+1300:], x[SR+1300:]*10**(-6/20.), atol=1e-14)


def test_tempo_change_and_same_string_replucks_keep_attack_on_grid(tmp_path):
    events = place([(0, Note(55, 3, .71).param(string=3)), (1, Note(57, 1, .82).param(string=3)),
                    (2, strum((None, 0, 2, 2, 1, 0), 1, spread=.07))])
    s = Song(Track('pick', PICK)(events), tempo=[(0, 120), (.5, 60), (1.5, 90)],
             sample_rate=SR, seed=141, loudness=None).compile()
    direct = replace(s, tracks=(replace(s.tracks[0], instrument=replace(PICK, pick_lead=0.).to_spec()),))
    a = render_score(s).audio
    b = render_score(direct).audio
    start = int(.75*SR)
    assert not np.array_equal(a[:, start-1200:start], b[:, start-1200:start])
    np.testing.assert_array_equal(a[:, start:start+SR//2], b[:, start:start+SR//2])
    np.testing.assert_array_equal(a, render_score(Score.from_json(s.to_json())).audio)
    assert write_midi(s, tmp_path/'s.mid').read_bytes() == write_midi(direct, tmp_path/'d.mid').read_bytes()


def test_multitrack_parallel_and_score_replay():
    voice = Note(57, .6, .75).param(string=3, pick_lead=.025, pick_level_db=-21.)
    pair = Track('near', PICK)(voice) | Track('far', PICK)(place([(.125, voice)]))
    score = Song(pair, bpm=105., sample_rate=SR, seed=6).compile()
    seq = render_score(score, workers=1).audio
    par = render_score(Score.from_json(score.to_json()), workers=2).audio
    np.testing.assert_array_equal(seq, par)


@pytest.mark.parametrize('name,x', [('pick_lead', -.01), ('pick_lead', .046), ('pick_lead', True),
                                    ('pick_level_db', -9.), ('pick_level_db', -61.), ('pick_level_db', np.nan)])
def test_bad_arguments(name, x):
    with pytest.raises(ValueError):
        take(**{name: x})
    with pytest.raises(ValueError):
        take(g=SteelGuitar(), **{name: x})


def test_constructor():
    with pytest.raises(ValueError):
        SteelGuitar(attack='unknown')
    with pytest.raises(ValueError):
        SteelGuitar(pick_lead=.025)
    with pytest.raises(ValueError):
        SteelGuitar(attack='prepared', pick_lead=float('nan'))


@pytest.mark.parametrize('rate', [8000, 24000, 44100, 48000])
def test_measure_contact(rate):
    frame = round(.001*rate)
    x = np.zeros(220*frame)
    x[20*frame:45*frame] = .05
    x[45*frame:] = 1.
    cue = pick_gesture(np.stack((x, -x)), rate)
    assert cue.release_s == pytest.approx(.043, abs=.0003)
    assert cue.lead_s == pytest.approx(.023, abs=.0003)
    assert cue.level_db == pytest.approx(-26., abs=.3)
    assert not cue.truncated
    assert set(cue.params()) == {'pick_lead', 'pick_level_db'}
    assert take(sr=rate, **cue.params())[0] is not None
    x[:45*frame] = 0.
    assert pick_gesture(x, rate).params() == {'pick_lead': 0.}
    x[:45*frame] = .1
    assert pick_gesture(x, rate).truncated


@pytest.mark.parametrize('x', [np.zeros(SR), np.ones(SR), np.ones(500),
                               np.full(SR, np.nan), np.zeros((SR, 2))])
def test_reject_invalid_clip(x):
    with pytest.raises(ValueError):
        pick_gesture(x, SR)


@pytest.mark.parametrize('rate', [8000, 24000, 44100, 48000])
@pytest.mark.parametrize('background', ['tail', 'room'])
def test_adaptive_floor_ignores_background_but_recovers_contact(rate, background):
    t = np.arange(round(.35*rate))/rate
    if background == 'tail':
        y = .056*np.exp(-4*t)*np.sin(2*np.pi*122*t)
    else:
        y = np.random.default_rng(rate).normal(0., .028, len(t))
    y += (t >= .120)*np.sin(2*np.pi*344*t)
    old = pick_gesture(y, rate, adaptive=False)
    assert old.truncated
    quiet = pick_gesture(y, rate)
    assert quiet.masked and not quiet.truncated
    assert quiet.params() == {'pick_lead': 0.}
    contact = .15*np.sin(2*np.pi*560*t)*((t >= .094) & (t < .12))
    new = pick_gesture(y+contact, rate)
    assert not new.masked and not new.truncated
    assert new.lead_s == pytest.approx(.024, abs=.003)
    assert new.level_db == pytest.approx(-16.5, abs=1.6)
    assert new.release_s == pytest.approx(.118, abs=.002)


def test_lead_estimation_works_within_short_recording_and_truncates_long_contact():
    x = np.zeros(5400)
    x[:45*24] = .05
    x[45*24:] = 1.
    assert pick_gesture(x, SR).truncated
    with pytest.raises(ValueError, match='100 ms'):
        pick_gesture(np.r_[np.zeros(5000), np.ones(400)], SR)


def test_isolated_background_spike_cannot_trigger_a_spurious_pick():
    x = np.full(SR//3, .012)
    x[82*24:83*24] = .024
    x[83*24:100*24] = .009
    x[100*24:] = 1.
    assert pick_gesture(x, SR, adaptive=False).lead_s > .01
    result = pick_gesture(x, SR)
    assert result.masked and result.params() == {'pick_lead': 0.}
