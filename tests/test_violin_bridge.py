from dataclasses import replace

import numpy as np
import pytest
from notes import Note, Rest, Score, Song, Track, Violin, cat
from notes.ears.bow_entry import (
    bow_engagement,
    entry_levels,
    fit_pressure_rise,
    fit_violin_attack_times,
    fit_violin_entry,
)
from notes.engine import build_instrument, render_score
from notes.engine.base import RenderContext, Voice
from notes.engine.bow_phrase import bow_phrases
from notes.engine.violin_bridge import _weights, envelope, phase_motion, string_path
from notes.export.midi import write_midi


@pytest.mark.parametrize("rate", [16000, 24000, 44100])
def test_string_crossing_preserves_both_pitches_and_leaves_slides_alone(rate):
    base = Violin.chamber(vibrato=0., bow_grain=0., bow_noise=0.)
    tuned = replace(base, crossing_time=.12)
    assert 'crossing_time' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, np.nan, -.1, .41):
        with pytest.raises(ValueError, match='crossing_time'):
            replace(base, crossing_time=bad)
    with pytest.raises(ValueError, match='crossing_time'):
        Violin(crossing_time=.12)

    def render(model, wires, width=.045):
        params = dict(bow_points=((.5-width/2, 0., .7), (.5+width/2, 7., .7)), _violin_strings=wires)
        v = Voice(440., 69, 1., .7, params)
        return model.voice(v, RenderContext(rate, 90), np.random.default_rng(42))

    for wires, width in [(("A", "A"), .045), (("D", "A"), .4)]:
        np.testing.assert_array_equal(render(base, wires, width), render(tuned, wires, width))
    x, y = [render(g, ("D", "A")) for g in (base, tuned)]
    np.testing.assert_array_equal(x[:int(.43*rate)], y[:int(.43*rate)])
    start, stop = int(.48*rate), int(.52*rate)
    power = abs(np.fft.rfft(y[start:stop]*np.hanning(stop-start), rate))**2
    assert min(power[440], power[659]) > 10*power[539]
    assert np.isfinite(y).all()


def test_finger_ring_follows_the_released_pitch_on_descending_open_changes():
    base = Violin.chamber(vibrato=0., bow_grain=0., bow_noise=0., contact_time=.14)
    tuned = replace(base, finger_ring=1.)
    assert 'finger_ring' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, np.nan, -.1, 1.01):
        with pytest.raises(ValueError, match='finger_ring'):
            replace(base, finger_ring=bad)
    with pytest.raises(ValueError, match='contact_time'):
        Violin.chamber(finger_ring=.5)

    def render(model, key, step):
        params = dict(bow_points=((.48, 0., .7), (.52, step, .7)), violin_string='D')
        v = Voice(440.*np.exp2((key-69)/12.), key, 1., .7, params)
        return model.voice(v, RenderContext(24000, 90), np.random.default_rng(42))

    for args in [(62, 7.), (69, -5.)]:
        np.testing.assert_array_equal(render(base, *args), render(tuned, *args))
    x, y = render(base, 69, -7.), render(tuned, 69, -7.)
    np.testing.assert_array_equal(x[:11000], y[:11000])
    diff = (y-x)[13200:15600]
    power = abs(np.fft.rfft(diff*np.hanning(len(diff)), 24000))**2
    assert abs(np.argmax(power)-440) < 6
    assert np.std(diff) > .01*np.std(x)
    np.testing.assert_array_equal(x[22000:], y[22000:])


def test_finger_contact_damps_fast_same_string_changes_only():
    base = Violin.chamber(vibrato=0., bow_grain=0., bow_noise=0., crossing_time=.12)
    tuned = replace(base, contact_time=.14)
    assert 'contact_time' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, np.nan, -.1, .41):
        with pytest.raises(ValueError, match='contact_time'):
            replace(base, contact_time=bad)
    with pytest.raises(ValueError, match='contact_time'):
        Violin(contact_time=.12)

    def render(model, wires=('A', 'A'), width=.045, step=7.):
        params = dict(bow_points=((.5-width/2, 0., .7), (.5+width/2, step, .7)), _violin_strings=wires)
        return model.voice(Voice(440., 69, 1., .7, params), RenderContext(24000, 90), np.random.default_rng(42))

    for args in [(('D', 'A'),), (('A', 'A'), .2), (('A', 'A'), .045, 1.)]:
        np.testing.assert_array_equal(render(base, *args), render(tuned, *args))
    x, y = render(base), render(tuned)
    np.testing.assert_array_equal(x[:10000], y[:10000])
    # The downstream body dispersion filter rings past the change.
    np.testing.assert_allclose(x[14000:], y[14000:], atol=2.e-7, rtol=0.)
    assert np.std(y[11760:12240]) < .7*np.std(x[11760:12240])


def test_crossing_pressure_changes_the_balance_only_during_a_string_change():
    base = Violin.chamber(crossing_time=.14, vibrato=0., bow_grain=0., bow_noise=0.)
    light = replace(base, crossing_pressure=-1.)
    firm = replace(base, crossing_pressure=1.)
    assert 'crossing_pressure' not in base.to_spec()
    assert build_instrument(light.to_spec()) == light
    with pytest.raises(ValueError, match='crossing_pressure'):
        Violin.chamber(crossing_pressure=.5)
    for bad in (True, np.nan, -1.1, 1.1):
        with pytest.raises(ValueError, match='crossing_pressure'):
            replace(base, crossing_pressure=bad)

    def render(model, wires=('D', 'A'), **extra):
        params = dict(bow_points=((.48, 0., .7), (.52, 7., .7)), _violin_strings=wires, **extra)
        return model.voice(Voice(440., 69, 1., .7, params), RenderContext(24000, 90), np.random.default_rng(42))

    np.testing.assert_array_equal(render(light), render(base, crossing_pressure=-1.))
    np.testing.assert_array_equal(render(light, ('A', 'A')), render(firm, ('A', 'A')))
    a, b = render(light), render(firm)
    np.testing.assert_array_equal(a[:10000], b[:10000])
    power = abs(np.fft.rfft(np.stack([a, b])[:, 11520:12480]*np.hanning(960), 24000))**2
    assert power[1, 440] > power[0, 440]*4
    assert power[1, 880] == pytest.approx(power[0, 880], rel=.05)


def test_phrase_fingering_keeps_stops_and_respects_explicit_strings():
    points = ((.2, 0., .6), (.245, 5., .6), (.52, 5., .6), (.565, 0., .6))
    v = Voice(493.88, 71, .8, .6, dict(bow_points=points))
    assert string_path(v, 'auto') == [2, 3, 3, 2]
    assert string_path(v, 'phrase') == [2, 2, 2, 2]
    forced = replace(v, params=dict(bow_points=points, _violin_strings=(None, 'E', 'E', None)))
    assert string_path(forced, 'phrase') == [2, 3, 3, 2]
    separate = replace(v, params=dict(bow_points=points, _violin_strings=(None, 'auto', 'auto', None)))
    assert string_path(separate, 'phrase') == [2, 3, 3, 2]
    with pytest.raises(ValueError, match='calibrated range'):
        string_path(replace(v, pitch=40), 'phrase')


def test_phrase_mode_roundtrip_and_single_stroke():
    kit = Violin.chamber(violin_string='phrase', crossing_time=.12, open_vibrato=.05, shift_vibrato=.7)
    assert build_instrument(kit.to_spec()) == kit
    with pytest.raises(ValueError, match='concert'):
        Violin(violin_string='phrase')
    voice = Voice(440., 69, .3, .7, {})
    a, b = [m.voice(voice, RenderContext(24000, 60), np.random.default_rng(42))
            for m in (kit, replace(kit, violin_string='auto'))]
    np.testing.assert_array_equal(a, b)

    def render(model, notes):
        song = Song(Track('line', model)(cat(notes).slur()), bpm=60, sample_rate=24000, loudness=None)
        return render_score(Score.from_json(song.compile().to_json())).audio

    notes = [Note(k, .3, .7) for k in (71, 76, 71)]
    np.testing.assert_array_equal(render(kit, notes), render(kit, [n.param(violin_string='A') for n in notes]))


def test_velocity_attack_times_and_continuous_bow():
    base = Violin.chamber()
    tuned = replace(base, attack_times=[[.4, .24], [.8, .08]])
    assert 'attack_times' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in ([(.4, 0.)], [(.4, np.nan)], [(.6, .2), (.4, .1)], [(True, .1)]):
        with pytest.raises(ValueError, match='attack_times'):
            replace(base, attack_times=bad)
    with pytest.raises(ValueError, match='attack_times'):
        Violin(attack_times=tuned.attack_times)
    for vel, attack in [(.25, .24), (.6, .16), (.9, .08)]:
        params = dict(bow_points=((0., 0., vel), (.4, 2., .9), (.7, 2., .6)))
        note = Voice(880., 81, .7, vel, params)
        a, b = [m.voice(note, RenderContext(24000, 90), np.random.default_rng(42))
                for m in (tuned, replace(base, attack=attack))]
        np.testing.assert_allclose(a, b, atol=1.e-10)


def test_bow_engagement_ignores_rumble_and_bounds_timing_loss():
    sr = 24000
    t = np.arange(sr)/sr
    x = np.sin(2*np.pi*880*t)*np.clip((t-.05)/.2, 0., 1.)
    a = bow_engagement(x, sr, 880.)
    b = bow_engagement(x+.5*np.cos(2*np.pi*35*t), sr, 880.)
    np.testing.assert_allclose(a, b, atol=.01)
    assert .07 <= a[0] <= .09
    with pytest.raises(ValueError):
        bow_engagement(x*0., sr, 880.)
    too_slow = (.25, *a[1:])
    normal = (a[0], *(v+1. for v in a[1:]))
    rows = [(k, .6, a, [normal, too_slow]) for k in (76, 80, 83)]
    assert fit_violin_attack_times(rows, [.12, .2]) == ((.6, .12),)
    for delay, expected in [(.004, .12), (.005, .2)]:
        shifted = (a[0]+delay, *normal[1:])
        samples = [(k, .6, a, [shifted, a]) for k in (76, 80, 83)]
        assert fit_violin_attack_times(samples, [.12, .2]) == ((.6, expected),)
    with pytest.raises(ValueError):
        fit_violin_attack_times(rows[:2], [.12, .2])


@pytest.mark.parametrize("rate", [16000, 24000, 44100])
def test_rosin_balance_preserves_low_notes_and_softens_upper_harmonics(rate):
    base = Violin.chamber(vibrato=0., bow_noise=0., partial_phase=1.)
    tuned = replace(base, rosin_balance=1.)
    assert "rosin_balance" not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    with pytest.raises(ValueError, match="rosin_balance"):
        Violin(rosin_balance=1.)
    for bad in (True, np.nan, 1.1, -.1):
        with pytest.raises(ValueError, match="rosin_balance"):
            replace(base, rosin_balance=bad)

    def render(model, key, **params):
        note = Voice(440*2**((key-69)/12), key, .7, .55, params)
        return model.voice(note, RenderContext(rate, 90), np.random.default_rng(42))

    np.testing.assert_array_equal(render(base, 62), render(tuned, 62))
    np.testing.assert_array_equal(render(base, 81), render(tuned, 81, rosin_balance=0.))
    a, b = [render(g, 81) for g in (base, tuned)]
    freq = np.fft.rfftfreq(len(a), 1./rate)
    spectra = abs(np.fft.rfft([a, b], axis=1))**2
    assert spectra[1, freq > 5400].sum() < spectra[0, freq > 5400].sum()*.5
    assert np.isfinite(b).all()


def test_partial_phase_is_bounded_and_independent_of_slur_length():
    rng = np.random.default_rng(42)
    t = np.arange(48000)/24000
    axis, curves = phase_motion(t, 1., rng)
    short, prefix = phase_motion(t[:24000], 1., rng)
    np.testing.assert_array_equal(short, axis[:len(short)])
    np.testing.assert_array_equal(prefix, np.asarray(curves)[:, :len(short)])
    assert np.max(np.abs(curves)) <= 1.15
    assert len(curves) == 4 and all(x[0] == 0 and x.std() > .05 for x in curves)
    assert rng.random() == np.random.default_rng(42).random()


@pytest.mark.parametrize("rate", [16000, 24000, 44100])
def test_partial_phase_changes_violin_harmonics_only(rate):
    base = Violin.chamber(vibrato=0., bow_noise=0., bow_texture=0., bow_grain=0.)
    model = replace(base, partial_phase=1.)
    assert 'partial_phase' not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    for bad in (True, np.nan, -.1, 1.1):
        with pytest.raises(ValueError, match='partial_phase'):
            replace(model, partial_phase=bad)
    with pytest.raises(ValueError, match='partial_phase'):
        Violin(partial_phase=1.)
    v = Voice(880., 81, .9, .7, {})
    a, b = [m.voice(v, RenderContext(rate, 90), np.random.default_rng(48)) for m in (base, model)]
    assert np.isfinite(b).all() and not np.array_equal(a, b)
    diff = (a-b)[rate//4:3*rate//4]
    power = abs(np.fft.rfft(diff*np.hanning(len(diff))))**2
    freq = np.fft.rfftfreq(len(diff), 1./rate)
    assert power[abs(freq-880.) < 80].sum() < power.sum()*1.e-5


@pytest.mark.parametrize("rate", [16000, 24000, 44100])
def test_violin_lift_preserves_stroke_and_releases_upper_modes_first(rate):
    base = Violin.chamber(vibrato=0., bow_noise=0., bow_texture=0., bow_grain=0.)
    tuned = replace(base, bow_release=1.)
    assert 'bow_release' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    with pytest.raises(ValueError, match='bow_release'):
        Violin(bow_release=1.)
    for bad in (True, np.nan, 1.1, -.1):
        with pytest.raises(ValueError, match='bow_release'):
            replace(base, bow_release=bad)
    np.testing.assert_array_equal(wave(base, 65, sr=rate), wave(tuned, 65, sr=rate))
    a, b = [wave(g, 81, sr=rate, length=1., vel=.9) for g in (base, tuned)]
    np.testing.assert_array_equal(a[:rate], b[:rate])
    assert len(a) == len(b) and b[-1] == 0.
    def power(x):
        u = x[round(1.16*rate):round(1.22*rate)]
        f = np.fft.rfftfreq(len(u), 1./rate)
        p = abs(np.fft.rfft(u*np.hanning(len(u))))**2
        return p[f > 1300].sum()/p[f < 1300].sum()
    assert power(b) < .05*power(a)


def test_violin_lift_only_at_end_of_connected_bow():
    model = Violin.chamber()
    notes = dict(bow_points=((0., 0., .4), (.25, 0., .4), (.3, 5., .9), (.7, 5., .9)))
    a, b = [wave(replace(model, bow_release=v), 69, sr=24000, length=.7, **notes) for v in (0., 1.)]
    np.testing.assert_array_equal(a[:16800], b[:16800])
    assert not np.array_equal(a[16800:], b[16800:])


def test_entry_fit_recovers_common_and_friction_gains():
    sr = 24000
    t = np.arange(sr)/sr
    rows = []
    for k in (76, 80, 83, 87):
        x = np.sin(2*np.pi*440*2**((k-69)/12)*t)
        friction = .08*np.sin(2*np.pi*284*t)
        preview = x+friction
        ref = np.where(t < .26, .5*x+friction, preview)
        rows.append((k, .6, .1*ref, preview))
    result = fit_violin_entry(rows, sr)
    assert result == fit_violin_entry(rows+rows[:1]*5, sr)
    np.testing.assert_allclose(result[0][1:5], -5.12, atol=.1)
    np.testing.assert_allclose(result[0][5:], 5.12, atol=.1)
    with pytest.raises(ValueError):
        fit_violin_entry(rows[:3], sr)
    with pytest.raises(ValueError):
        fit_violin_entry([(76, .5, t*0., preview)], sr)


def test_violin_entry_is_local_to_upper_attacks():
    base = Violin.chamber(air_mode=(284., 9., -18., -30.))
    table = [[.35]+[3.]*8, [.9]+[1.]*8]
    tuned = replace(base, entry_profile=table)
    assert 'entry_profile' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in [table[::-1], table[:1]*2, [[.5]+[np.nan]*8], [[.5]+[10.]*8]]:
        with pytest.raises(ValueError, match='entry_profile'):
            replace(base, entry_profile=bad)
    with pytest.raises(ValueError, match='entry_profile'):
        Violin(entry_profile=table)
    np.testing.assert_array_equal(wave(base, 65), wave(tuned, 65))
    np.testing.assert_array_equal(wave(base, 81, legato=True), wave(tuned, 81, legato=True))
    a, b = [wave(g, 81, sr=24000, length=1.1) for g in (base, tuned)]
    assert np.std(b[:2400]) > np.std(a[:2400])
    np.testing.assert_array_equal(a[13200:], b[13200:])


def test_entry_fit_uses_distinct_keys_and_ignores_gain():
    a = wave(Violin.concert(), length=1.2)
    assert entry_levels(a, 16000) == pytest.approx(entry_levels(-.1*a, 16000))
    for bad in (a[:1000], a*np.nan, a*0):
        with pytest.raises(ValueError):
            entry_levels(bad, 16000)
    levels = np.array([-12., -10., -7.])
    rows = [(k, levels-3., levels, levels-6.) for k in (64, 65, 66)]
    assert fit_pressure_rise(rows + [(67, levels, levels, levels-6.)]*6) == pytest.approx(.5)
    with pytest.raises(ValueError):
        fit_pressure_rise(rows[:1]*4)
    with pytest.raises(ValueError):
        fit_pressure_rise([(k, levels, levels, levels) for k in range(60, 64)])


def wave(source, pitch=69.0, *, sr=16000, length=0.48, vel=0.65, seed=82, **params):
    v = Voice(440 * 2 ** ((pitch - 69) / 12), pitch, length, vel, params)
    return source.voice(v, RenderContext(sr, 60.0), np.random.default_rng(seed))


@pytest.mark.parametrize("sr", [16000, 24000, 44100])
def test_air_mode_follows_friction_and_keeps_low_notes(sr):
    base = Violin.chamber()
    tuned = replace(base, air_mode=[284., 9., -18., -29.])
    assert 'air_mode' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in ((80., 9., -18., -29.), (284., np.nan, -20., -20.), (284., 9., True, -25.), (1.,)):
        with pytest.raises(ValueError, match='air_mode'):
            replace(base, air_mode=bad)
    with pytest.raises(ValueError, match='air_mode'):
        Violin(air_mode=tuned.air_mode)
    np.testing.assert_array_equal(wave(base, 57, sr=sr), wave(tuned, 57, sr=sr))
    np.testing.assert_array_equal(wave(base, 84, sr=sr, bow_noise=0.), wave(tuned, 84, sr=sr, bow_noise=0.))
    delta = wave(tuned, 84, sr=sr, length=.9)-wave(base, 84, sr=sr, length=.9)
    power = abs(np.fft.rfft(delta*np.hanning(len(delta))))**2
    f = np.fft.rfftfreq(len(delta), 1./sr)
    assert abs(f[np.argmax(power)]-284.) < 25.


def test_string_tables_follow_fingering_and_allow_note_override():
    a = ((76, .65, -5., 3.),)
    e = ((76, .65, 6.),)
    v = Violin.chamber(string_responses={"A": a, "E": e})
    assert build_instrument(v.to_spec()) == v
    assert 'string_responses' not in Violin.chamber().to_spec()
    for name, table in [('A', a), ('E', e), ('auto', e), ('D', ())]:
        np.testing.assert_array_equal(wave(v, 76, violin_string=name),
                                      wave(Violin.chamber(bow_response=table), 76, violin_string=name))
    np.testing.assert_array_equal(wave(v, 76, bow_response=()), wave(Violin.chamber(), 76))
    with pytest.raises(ValueError):
        Violin(string_responses={'A': a})
    for bad in [{'E': ((75, .65, 2.),)}, {'C': a}, [('A', a), ('A', e)]]:
        with pytest.raises(ValueError):
            Violin.concert(string_responses=bad)


def test_missing_violin_stop_uses_fallback_even_between_calibrated_notes():
    from notes.engine.violin_bridge import response_names

    tables = {'E': ((76, .65, 8.), (78, .65, 8.))}
    v = Violin.chamber(string_responses=tables)
    np.testing.assert_array_equal(wave(v, 77), wave(Violin.chamber(), 77))
    fallback = ((77, .65, -4.),)
    np.testing.assert_array_equal(wave(replace(v, bow_response=fallback), 77),
                                  wave(Violin.chamber(bow_response=fallback), 77))
    params = dict(bow_points=((0., 0., .65), (.4, 1., .65), (.8, 2., .65)))
    assert response_names(Voice(659.25, 76, 1., .65, params), 'auto', tables) == ['E', None, 'E']


def test_violin_response_blends_db_across_same_pitch_string_change():
    from notes.engine.bow_phrase import string_response_path
    from notes.engine.violin_bridge import NAMES, string_path

    params = dict(bow_points=((.4, 0., .65), (.6, 0., .65)), _violin_strings=('A', 'auto'))
    v = Voice(659.25, 76, 1., .65, params)
    names = [NAMES[i] for i in string_path(v, 'auto')]
    rows = {'A': ((76, .65, -8., 4.),), 'E': ((76, .65, 6.),)}
    t = np.array([.1, .5, .9])
    gains = string_response_path(v, names, rows, (), t, np.full(3, 76.), np.full(3, .65))
    np.testing.assert_allclose(20*np.log10(gains), [[-8., 4.], [-1., 2.], [6., 0.]], atol=1e-10)


def test_short_period_with_dominant_fifth_partial_keeps_pitch_validation():
    from notes.ears.vibrato import steady_levels

    sr = 24000
    phase = 2*np.pi*1760*np.arange(sr)/sr
    x = np.sin(phase) + 1.4*np.sin(5*phase)
    levels = steady_levels(x, sr, 1760., count=6)
    assert levels[4]-levels[0] == pytest.approx(20*np.log10(1.4), abs=.5)
    with pytest.raises(ValueError):
        steady_levels(x, sr, 1550., count=6)


def test_fit_violin_strings_discards_old_corrections_and_pools_repeats():
    from notes.ears import fit_violin_strings

    v = Violin.concert(vibrato=0.)
    a = wave(v, 76, length=1.1, violin_string='A')[:16000]
    dry = [('A', 76, .65, a)]
    old = replace(v, string_responses={'A': ((76, .65, 9.),)})
    rows = fit_violin_strings(old, dry*2, 16000, count=4)
    assert rows == fit_violin_strings(v, dry, 16000, count=4)
    assert rows[0][0] == 'A' and len(rows[0][1]) == 1
    with pytest.raises(ValueError):
        fit_violin_strings(v, [('auto', 76, .65, a)], 16000)


def test_chamber_violin_preserves_motion_and_roundtrips():
    solo = Violin.chamber()
    assert 0 < solo.vibrato < Violin.concert().vibrato
    assert Violin.chamber(vibrato=0.) == replace(solo, vibrato=0.)
    y = wave(solo, 86, length=1.2)
    assert np.isfinite(y).all() and np.std(y) > 0
    np.testing.assert_array_equal(y, wave(build_instrument(solo.to_spec()), 86, length=1.2))
    assert not np.array_equal(y, wave(replace(solo, bow_fluctuation=0.), 86, length=1.2))


@pytest.mark.parametrize("rate", [16000, 44100, 96000])
def test_pressure_rise_has_one_entry_and_preserves_sustain(rate):
    base = Violin.concert(bow_capture=1.)
    new = replace(base, pressure_rise=1.)
    assert "pressure_rise" not in base.to_spec()
    assert build_instrument(new.to_spec()) == new
    with pytest.raises(ValueError, match="pressure_rise"):
        Violin(pressure_rise=.6)
    for bad in (True, np.nan, 1.01, -.1):
        with pytest.raises(ValueError, match="pressure_rise"):
            replace(base, pressure_rise=bad)
    ratios = []
    for vel in (.35, .65, .9):
        params = dict(sr=rate, vel=vel, length=1.1)
        a, b = [wave(g, **params) for g in (base, new)]
        n = round(.08*rate)
        ratios.append(np.linalg.norm(b[:n])/np.linalg.norm(a[:n]))
        np.testing.assert_array_equal(a[round(.54*rate):], b[round(.54*rate):])
        np.testing.assert_array_equal(b, wave(base, pressure_rise=1., **params))
    assert 0 < ratios[0] < ratios[1] < ratios[2] < 1.
    np.testing.assert_array_equal(wave(base, sr=rate, legato=True), wave(new, sr=rate, legato=True))
    np.testing.assert_array_equal(wave(new, sr=rate, vel=.36), wave(new, sr=rate, vel=.36, soft_entry=1.))


@pytest.mark.parametrize("rate", [16000, 44100, 96000])
def test_soft_entry_preserves_loud_notes_sustain_and_legato(rate):
    a = Violin.concert(bow_capture=1., bow_texture=1.)
    b = replace(a, soft_entry=1.)
    assert "soft_entry" not in a.to_spec()
    assert build_instrument(b.to_spec()) == b
    for opts in (dict(vel=.65), dict(vel=.9), dict(vel=.4, legato=True)):
        np.testing.assert_array_equal(wave(a, sr=rate, **opts), wave(b, sr=rate, **opts))
    for length in (.18, 1.):
        opts = dict(vel=.42, sr=rate, length=length)
        old, new = (wave(inst, **opts) for inst in (a, b))
        end = round(min(.46, length*.5)*rate)
        assert np.linalg.norm(new[:end]) < np.linalg.norm(old[:end])
        np.testing.assert_array_equal(old[end:], new[end:])
        np.testing.assert_array_equal(old, wave(b, **opts, soft_entry=0.))


def test_soft_entry_validation():
    with pytest.raises(ValueError, match="soft_entry"):
        Violin(soft_entry=.8)
    for bad in (True, np.nan, -1., 1.1):
        with pytest.raises(ValueError, match="soft_entry"):
            Violin.concert(soft_entry=bad)
        with pytest.raises(ValueError, match="soft_entry"):
            wave(Violin.concert(), soft_entry=bad)


@pytest.mark.parametrize("rate", [16000, 44100, 96000])
def test_capture_only_changes_initial_friction(rate):
    base = Violin.concert()
    model = replace(base, bow_capture=1.)
    assert "bow_capture" not in base.to_spec()
    assert build_instrument(model.to_spec()) == model
    a = wave(base, sr=rate, length=1.2)
    b = wave(model, sr=rate, length=1.2)
    assert np.isfinite(b).all() and np.any(a[:rate//10] != b[:rate//10])
    np.testing.assert_array_equal(a[round(.6*rate):], b[round(.6*rate):])
    np.testing.assert_array_equal(a, wave(model, sr=rate, length=1.2, bow_capture=0.))
    for opts in (dict(legato=True), dict(bow_noise=0.)):
        np.testing.assert_array_equal(wave(base, sr=rate, **opts), wave(model, sr=rate, **opts))


def test_bow_capture_on_a_slur():
    line = cat(Note(67, .8), Note(72, .6), Note(69, .4).rebow()).slur("rise")

    def play(amount):
        track = Track("violin", Violin.concert(bow_capture=amount))
        return Song(track(line), bpm=60., sample_rate=16000, seed=64, loudness=None).compile()

    a, b = play(0.), play(1.)
    assert a.events == b.events
    x, y = render_score(a).audio, render_score(Score.from_json(b.to_json())).audio
    assert np.any(x[:, :1600] != y[:, :1600])
    np.testing.assert_array_equal(x[:, 10000:], y[:, 10000:])


def test_bow_capture_bounds():
    with pytest.raises(ValueError, match="bow_capture"):
        Violin(bow_capture=1.)
    for value in (True, np.nan, -1., 1.1):
        with pytest.raises(ValueError, match="bow_capture"):
            Violin.concert(bow_capture=value)
        with pytest.raises(ValueError, match="bow_capture"):
            wave(Violin.concert(), bow_capture=value)


@pytest.mark.parametrize("wire,key", [("G", 58), ("D", 68), ("A", 73), ("E", 80)])
def test_capture_respects_string_and_short_gate(wire, key):
    source = Violin.concert(violin_string=wire, attack=.06)
    a = wave(source, pitch=key, length=.19, sr=24000)
    b = wave(source, pitch=key, length=.19, sr=24000, bow_capture=1.)
    assert np.linalg.norm(b[:960] - a[:960]) > 1.e-6
    np.testing.assert_array_equal(a[1800:], b[1800:])


def test_disabled_and_spec():
    v = Violin()
    spec = v.to_spec()
    for name in ("violin_model", "violin_string", "bow_grain"):
        spec.pop(name)
    np.testing.assert_array_equal(wave(v), wave(build_instrument(spec)))
    solo = Violin.concert(violin_string="D", bow_grain=0.6)
    assert solo == build_instrument(solo.to_spec())
    assert not np.array_equal(wave(v), wave(solo))


@pytest.mark.parametrize(
    "bad",
    [
        dict(violin_string="B"),
        dict(violin_string=0),
        dict(bow_grain=-0.1),
        dict(bow_grain=np.nan),
        dict(bow_grain=True),
        dict(bow_grain=2.0),
    ],
)
def test_bad_fingering_and_texture(bad):
    with pytest.raises(ValueError):
        Violin.concert(**bad)
    with pytest.raises(ValueError):
        wave(Violin.concert(), **bad)


def test_wrong_model_or_unplayable_stop():
    with pytest.raises(ValueError):
        Violin(violin_model="missing")
    with pytest.raises(ValueError):
        Violin(violin_string="D")
    for key, wire in ((75, "E"), (73, "G"), (87, "A"), (54, "G"), (106, "E")):
        with pytest.raises(ValueError, match="violin_string"):
            wave(Violin.concert(), key, violin_string=wire)


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000, 96000])
def test_boundaries_and_silence(rate):
    v = Violin.concert()
    for k in (55, 69, 105):
        y = wave(v, k, sr=rate, length=0.083)
        assert len(y) == round(0.083 * rate) + round(v.release * rate)
        assert np.isfinite(y).all() and y[0] == y[-1] == 0.0 and abs(y).max() > 0.001
    assert not wave(v, vel=0.0, sr=rate).any()
    assert not wave(v, length=0.0, sr=rate).any()


def test_vibrato_does_not_change_fingering():
    v = Violin.concert(vibrato=0.43)
    np.testing.assert_array_equal(wave(v), wave(v, violin_string="A"))
    np.testing.assert_array_equal(wave(v, 68.95), wave(v, 68.95, violin_string="D"))
    v = replace(v, vibrato=0.0, bow_grain=0.0, bow_noise=0.0)
    # Compare energy ratios, not just level or a random phase.
    ratios = []
    for wire in ("G", "D", "A"):
        y = wave(v, violin_string=wire, length=1.5)[12000:20000]
        z = abs(np.fft.rfft(np.hanning(len(y)) * y))
        ratios.append(20 * np.log10(z[220 * np.arange(2, 11)] / z[220]))
    # Each fingering changes the balance across the first ten partials.
    assert np.median(np.ptp(ratios, axis=0)) > 2.0
    assert np.all(np.diff(np.mean(ratios, axis=1)) > 0.5)


def test_changes_within_slur_keep_midi_and_survive_roundtrip(tmp_path):
    a = Note(69, 0.5)
    b = a.param(violin_string="G")
    c = a.param(violin_string="A")
    line = cat(b, a, c.rebow(), Rest(0.25), a, b).slur().bow_dynamics([(0.0, -3.0), (0.5, 2.0), (1.0, -4.0)])
    v = Violin.concert(violin_string="D")
    s = Song(Track("solo", v)(line), tempo=[(0, 120.0), (1.0, 90.0)], sample_rate=16000).compile()
    first, second = bow_phrases(s.events, s.tempo_map(), fingerings=True)
    assert first.param("_violin_strings") == ("G", None, None, "A")
    assert second.param("_violin_strings") == (None, "G")
    times = np.array([0.0, 0.25, 0.4, 0.75])
    w = _weights(Voice(440, 69, 1.0, 0.6, dict(first.params)), "D", times)
    np.testing.assert_allclose(
        w, [[1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], atol=1.0e-9
    )
    before = Song(Track("solo", Violin())(cat(a, a, a, Rest(0.25), a, a)), tempo=s.tempo, sample_rate=16000).compile()
    assert write_midi(s, tmp_path / "s.mid").read_bytes() == write_midi(before, tmp_path / "b.mid").read_bytes()
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)
    with pytest.raises(ValueError, match="common"):
        bow_phrases(s.events, s.tempo_map())


def test_motion_noise_and_velocity():
    v = Violin.concert(vibrato=0.0, bow_noise_seed=10)
    np.testing.assert_array_equal(wave(v), wave(v))
    assert not np.allclose(wave(v), wave(v, bow_grain=0))
    assert not np.allclose(wave(v), wave(v, bow_noise_seed=1))
    np.testing.assert_array_equal(wave(v, bow_noise=0.0), wave(v, bow_noise=0.0, bow_noise_seed=4))
    for k in (55, 63, 69, 78, 94):
        rms = [np.linalg.norm(wave(v, k, vel=a)) for a in (0.35, 0.5, 0.65, 0.9)]
        assert np.all(np.diff(rms) > 0.0)


def test_loud_bow_rises_and_releases_faster():
    t = np.arange(2500) / 1000.0
    quiet = envelope(t, 2.0, 0.12, 0.5, 0.35, 0.35)
    loud = envelope(t, 2.0, 0.12, 0.5, 0.9, 0.9)
    assert quiet[100] < 0.5 * loud[100] and quiet[1000] == loud[1000]
    assert quiet[2100] > loud[2100] and quiet[-1] < 0.001


def test_color_endpoints_are_distinct_and_continuous():
    v = Violin.concert()
    np.testing.assert_array_equal(wave(v), wave(replace(v, violin_color=0.0)))
    bright = replace(v, violin_color=1.0)
    assert bright == build_instrument(bright.to_spec())
    assert not np.allclose(wave(bright), wave(v))
    np.testing.assert_allclose(wave(bright), wave(replace(v, violin_color=0.9999999)), atol=1.0e-6)
    for bad in (None, False, -1.0, 1.01, np.inf, np.nan):
        with pytest.raises(ValueError):
            Violin.concert(violin_color=bad)
    with pytest.raises(ValueError):
        Violin(violin_color=1.0)
