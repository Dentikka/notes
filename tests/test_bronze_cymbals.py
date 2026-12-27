from dataclasses import replace

import numpy as np
import pytest
from notes import DrumKit, Note, RockKit, Song, Track, steps
from notes.engine import RenderContext, Voice, build_instrument
from notes.engine.cymbals import bronze
from notes.engine.mixer import _render_voices
from notes.export.midi import write_midi
from notes.ir import GM_DRUMS, Score
from notes.performance import read_midi_performance

KIT = RockKit(cymbal_model='bronze')


def hit(name, sr=12000, seed=271, kit=KIT, dur=.1, vel=.75, **kwargs):
    v = Voice(440., GM_DRUMS[name], dur, vel, kwargs)
    return kit.voice(v, RenderContext(sr, 60), np.random.default_rng(seed))


@pytest.mark.parametrize('name', ['ride', 'ride_bell', 'crash', 'china'])
@pytest.mark.parametrize('sr', [8000, 22050, 44100, 48000])
def test_cymbal_range_and_tail(name, sr):
    x = hit(name, sr, decay=.25)
    assert len(x) == 2*sr and np.isfinite(x).all()
    assert x[0] == x[-1] == 0. and np.max(abs(x)) > .08
    assert np.std(x[sr:]) > 1e-6
    assert KIT.release_time_for({'decay': .25}) >= len(x)/sr
    assert np.array_equal(x, hit(name, sr, kit=replace(KIT, decay=.25)))


def test_same_plate_stick_randomness_and_tuning():
    def resonance(x):
        z = x[4800:24000]
        hz = np.fft.rfftfreq(len(z), 1./12000.)
        return hz[np.argmax(abs(np.fft.rfft(z*np.hanning(len(z)))))]

    x = hit('ride_bell', seed=2)
    y = hit('ride_bell', seed=16)
    assert not np.array_equal(x, y)
    assert resonance(x) == pytest.approx(1650., abs=2.)
    assert resonance(y) == pytest.approx(1650., abs=2.)
    assert resonance(hit('ride_bell', tune=-12.)) == pytest.approx(825., abs=2.)
    assert np.array_equal(x, hit('ride_bell', seed=2))


def test_ride_endpoints_and_continuous_power_mix():
    bell = hit('ride_bell')
    bow = hit('ride')
    np.testing.assert_array_equal(bell, hit('ride', ride_position=0.))
    np.testing.assert_array_equal(bow, hit('ride_bell', ride_position=1.))
    assert np.linalg.norm(bow-hit('ride', ride_position=.999999)) < .01*np.linalg.norm(bow)

    def raw(position):
        return bronze(12000, np.random.default_rng(1321), 'ride', .78, 1., .4, position)
    np.testing.assert_allclose(raw(.25), .5*raw(1.)+np.sqrt(.75)*raw(0.), atol=1e-12)


def test_grab_on_same_plate_preserves_other_plate_and_later_strokes():
    sr = 12000
    track = Track('kit', KIT)
    # The beat at which the bell note ends comes after a tempo change.
    def render(part):
        s = Song(track(part), tempo=[(0, 60), (.5, 120)], sample_rate=sr, seed=42).compile()
        return _render_voices(KIT, s.events, s.tempo_map(), RenderContext(sr, 60, seed=42), 4*sr, 'kit')

    stroke = Note(51, .1)
    bell = Note(53, .75).shift(.25)
    crash = Note(49, .1).shift(.12)
    china = Note(52, .12).shift(.25)
    next_hit = Note(51, .15).shift(1.)
    before = render(stroke | bell | crash | china | next_hit)
    after = render(stroke | Note(53, .75).param(cymbal_choke=True).shift(.25) | crash | china | next_hit)
    unaffected = render(crash | china | next_hit)
    np.testing.assert_array_equal(before[:9000], after[:9000])
    np.testing.assert_allclose(after[9900:], unaffected[9900:], atol=1e-12)
    assert np.std(before[9900:]-after[9900:]) > .0001


@pytest.mark.parametrize('key', ['ride', 'ride_bell', 'china', 'crash'])
def test_voice_grab_can_only_shorten(key):
    a = hit(key, dur=.2, cymbal_choke=True)
    b = hit(key)
    np.testing.assert_array_equal(a[:2400], b[:2400])
    assert len(a) == 3300 and a[-1] == 0.
    assert not hit(key, vel=0.).any()


def test_notation_midi_and_replay(tmp_path):
    part = steps(ride='x...', ride_bell='.x..', china='..x.', crash='...x')
    s = Song(Track('bronze', KIT)(part), sample_rate=16000).compile()
    assert [int(e.pitch) for e in s.events] == [51, 53, 52, 49]
    assert build_instrument(Score.from_json(s.to_json()).track('bronze').instrument) == KIT
    p = read_midi_performance(write_midi(s, tmp_path/'cymbals.mid'))
    assert [(n.pitch, n.channel) for n in p.notes] == [(51, 9), (53, 9), (52, 9), (49, 9)]
    for name in ('ride_bell', 'china'):
        assert hit(name, kit=DrumKit()).any()
        assert len(hit(name, kit=RockKit())) <= 12000*RockKit().release_time()


def test_other_kit_pieces_unchanged():
    for name in ('kick', 'snare', 'hat', 'tom_lo', 'cowbell'):
        np.testing.assert_array_equal(hit(name), hit(name, kit=RockKit()))


@pytest.mark.parametrize('name', ['ride', 'ride_bell', 'china', 'crash'])
def test_focus_redistributes_power_but_does_not_change_hit_velocity(name):
    a = hit(name, sr=24000, decay=.35)
    b = hit(name, sr=24000, decay=.35, cymbal_focus=1.)
    np.testing.assert_array_equal(b, hit(name, sr=24000, kit=replace(KIT, cymbal_focus=1.), decay=.35))
    assert abs(a).max() == pytest.approx(abs(b).max())
    def ratio(x):
        y = abs(np.fft.rfft(x[:12000]))**2
        return y[2600:5250].sum()/y[75:900].sum()
    assert ratio(b) > 10.*ratio(a)
    for other in ('hat', 'kick'):
        np.testing.assert_array_equal(hit(other), hit(other, kit=replace(KIT, cymbal_focus=1.)))


@pytest.mark.parametrize('name,params', [
    ('ride', {'ride_position': True}), ('ride', {'ride_position': np.nan}), ('ride', {'ride_position': -.5}),
    ('crash', {'ride_position': .3}), ('snare', {'cymbal_choke': True}), ('china', {'cymbal_choke': 1}),
    ('hat', {'cymbal_focus': .4}), ('ride', {'cymbal_focus': 1.01}),
])
def test_bad_event_controls(name, params):
    with pytest.raises(ValueError):
        hit(name, **params)
    with pytest.raises(ValueError):
        KIT.release_time_for({'sound': name, **params})


def test_invalid_kit_and_legacy_position():
    with pytest.raises(ValueError):
        RockKit(cymbal_model='other')
    with pytest.raises(ValueError):
        hit('ride', kit=RockKit(), ride_position=0.)
    with pytest.raises(ValueError):
        RockKit(cymbal_focus=.5)
