from dataclasses import replace

import numpy as np
import pytest
from notes import ElectricGuitar, Note, Song, SpectralBank, SpectralGuide, Track
from notes.engine import RenderContext, render_score
from notes.engine.mixer import _render_track, _render_voices
from notes.engine.string_model import _loss_filter, steel_string
from notes.ir import Score

GUITAR = ElectricGuitar(damp_replucks=True)
GUIDE = SpectralGuide(bank=SpectralBank())


def score(instrument, part, fx=()):
    return Song(Track('g', instrument, fx=fx)(part), seed=127, sample_rate=22050,
                loudness=None, bpm=60).compile()


@pytest.mark.parametrize('string', [None, 5, 6])
def test_repluck_damps_only_the_same_assigned_string_in_both_paths(string):
    a = Note(45, .8).param(string=5)
    b = Note(47, .2)
    part = score(GUITAR, a | (b.param(string=string) if string else b).shift(.3))
    ctx = RenderContext(22050, 60)
    for inst in (GUITAR, GUIDE.bank):
        def render(events, source, instrument=inst):
            return _render_voices(instrument, events, part.tempo_map(), ctx, ctx.sr, 'g', choke_source=source)

        y = render(part.events, GUITAR)
        old = render(part.events, ElectricGuitar())
        if string == 5:
            start = ctx.samples(.3)
            np.testing.assert_array_equal(y[:start-ctx.samples(.005)], old[:start-ctx.samples(.005)])
            np.testing.assert_array_equal(y[start:], render(part.events[1:], GUITAR)[start:])
            assert y[start-1] == 0 and np.linalg.norm(old[start:]-y[start:]) > .01
        else:
            np.testing.assert_array_equal(y, old)


def test_guide_between_pickup_and_shared_amplifier():
    part = (Note(45, .6).param(string=5) | Note(52, .6).param(string=4)
            | Note(47, .25).param(string=5).shift(.31)).shift(.25)
    guitar = replace(GUITAR, pickup_guide=GUIDE)
    s = score(guitar, part)
    offset, y, _ = _render_track(s, 'g')
    ctx = RenderContext(22050, 60, seed=127, offset=offset)

    def voices(inst):
        return _render_voices(inst, s.events, s.tempo_map(), ctx, y.shape[1], 'g', offset, choke_source=guitar)[None]

    pickup, amp, cabinet = GUITAR.inserts()
    x = GUIDE.process(pickup.process(voices(GUITAR), ctx), ctx, guide=voices(GUIDE.bank))
    expected = cabinet.process(amp.process(x, ctx), ctx)/np.sqrt(2)
    np.testing.assert_allclose(y[0], expected[0], atol=1e-7)
    np.testing.assert_array_equal(y, _render_track(Score.from_json(s.to_json()), 'g')[1])
    assert not np.array_equal(y, _render_track(score(GUITAR, part, (GUIDE,)), 'g')[1])
    # In direct mode the pickup guide and first track FX agree irrespective of pan gain.
    direct = replace(GUITAR, amplified=False)
    np.testing.assert_allclose(render_score(score(replace(direct, pickup_guide=GUIDE), part)).audio,
                               render_score(score(direct, part, (GUIDE,))).audio, atol=1e-7)


def test_inactive_path_matches_legacy_and_invalid_settings_fail():
    note = Note(45, .3)
    muted = replace(GUIDE, amount=0)
    baseline = score(ElectricGuitar(), note)
    old = baseline.to_dict()
    for key in ('damp_replucks', 'pickup_guide', 'mute_loss_tilt', 'mute_rise', 'guide_muted', 'mute_reference_pitch'):
        del old['tracks'][0]['instrument'][key]
    with_bypass = score(ElectricGuitar(pickup_guide=muted), note)
    np.testing.assert_array_equal(render_score(Score.from_dict(old)).audio, render_score(with_bypass).audio)
    for bad in (True, {'type': 'filter'}, ElectricGuitar()):
        with pytest.raises(ValueError, match='pickup_guide'):
            ElectricGuitar(pickup_guide=bad)
    with pytest.raises(ValueError, match='damp_replucks'):
        ElectricGuitar(damp_replucks=1)
    with pytest.raises(ValueError, match='string'):
        render_score(score(GUITAR, note.param(string=7)))


def test_muted_bypass_rejoins_open_notes_before_the_common_amp():
    guitar = replace(GUITAR, pickup_guide=GUIDE, guide_muted=False)
    held = Note(45, .8).param(string=5) | Note(52, .75).param(string=4)
    stop = Note(47, .2).param(string=5, palm_mute=True).shift(.3)
    s = score(guitar, held | stop)
    offset, y, _ = _render_track(s, 'g')
    ctx = RenderContext(22050, 60, seed=127, offset=offset)
    pickup, amp, cabinet = GUITAR.inserts()

    def render(inst, muted):
        return _render_voices(inst, s.events, s.tempo_map(), ctx, y.shape[1], 'g', offset,
                              choke_source=guitar, palm_mute=muted)[None]

    ringing = GUIDE.process(pickup.process(render(GUITAR, False), ctx), ctx, guide=render(GUIDE.bank, False))
    palm = pickup.process(render(GUITAR, True), ctx)
    expected = cabinet.process(amp.process(ringing+palm, ctx), ctx)
    np.testing.assert_allclose(y[0], expected[0]/np.sqrt(2), atol=1e-7)
    np.testing.assert_array_equal(y, _render_track(Score.from_json(s.to_json()), 'g')[1])
    np.testing.assert_array_equal(render_score(score(guitar, stop)).audio, render_score(score(GUITAR, stop)).audio)
    with pytest.raises(ValueError, match='guide_muted'):
        replace(guitar, guide_muted=0)


@pytest.mark.parametrize('rate', [22050, 44100, 48000])
@pytest.mark.parametrize('pitch,decay', [(82., .5), (147., 3.72), (440., .1238), (988., .7)])
def test_contact_loss_conserves_fundamental_and_accelerates_upper_partials(rate, pitch, decay):
    def magnitude(tilt, harmonic):
        g, a = _loss_filter(pitch, rate, decay, .3*decay, tilt)
        assert 0 < g < 1 and -1 < a <= 0
        w = 2*np.pi*pitch*harmonic/rate
        return g*(1+a)/abs(1+a*np.exp(-1j*w))

    for tilt in (0., .18, .95):
        assert magnitude(tilt, 1) == pytest.approx(10**(-3/(pitch*decay)), abs=1e-12)
        wave = steel_string(pitch, rate, rate, np.random.default_rng(42), t60=decay,
                            t60_high=.3*decay, loss_tilt=tilt)
        assert np.isfinite(wave).all() and abs(wave).max() < 5
    assert magnitude(.95, 4) < magnitude(.18, 4) < magnitude(0., 4)


@pytest.mark.parametrize('name,valid,invalid', [('mute_loss_tilt', .18, .96), ('mute_rise', .025, .11)])
def test_muted_controls_are_local_and_round_trip(name, valid, invalid):
    note = Note(45, .45)
    muted = note.param(palm_mute=True)

    def render(part, inst=GUITAR):
        return render_score(Score.from_json(score(inst, part).to_json())).audio

    inst = replace(GUITAR, **{name: valid})
    np.testing.assert_array_equal(render(note), render(note, inst))
    np.testing.assert_array_equal(render(muted.param(**{name: valid})), render(muted, inst))
    np.testing.assert_array_equal(render(muted), render(muted.param(**{name: 0}), inst))
    assert not np.array_equal(render(muted), render(muted, inst))
    with pytest.raises(ValueError, match='palm_mute'):
        render(note.param(**{name: valid}))
    for value in (True, np.nan, -1, invalid):
        with pytest.raises(ValueError, match=name):
            replace(GUITAR, **{name: value})
    with pytest.raises(ValueError, match=name):
        render(muted.param(**{name: invalid}))


@pytest.mark.parametrize('pitch,anchor', [(40, 50), (45, 50), (45, 62), (50, 50), (60, 50)])
def test_muted_bass_extrapolation_is_bounded_and_only_changes_fundamental(pitch, anchor):
    note = Note(pitch, .5)
    muted = note.param(palm_mute=True)
    guitar = replace(GUITAR, mute_loss_tilt=.18, mute_rise=.024)
    low = replace(guitar, mute_reference_pitch=anchor)

    def wave(inst, part):
        return render_score(Score.from_json(score(inst, part).to_json())).audio

    ratio = min(2., max(1., 2**((anchor-pitch)/12)))
    np.testing.assert_array_equal(wave(low, muted), wave(guitar, muted.param(partial_t60_scales=(ratio,))))
    np.testing.assert_array_equal(wave(low, note), wave(guitar, note))
    custom = muted.param(partial_t60_scales=(1.1, .9))
    np.testing.assert_array_equal(wave(low, custom), wave(guitar, custom))
    with pytest.raises(ValueError, match='mute_reference_pitch'):
        replace(guitar, mute_reference_pitch=float('nan'))
