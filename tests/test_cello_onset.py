import numpy as np
import pytest
from notes import Cello, Note, Score, Song, Track, cat
from notes.ears.bow_entry import bow_rise
from notes.engine import RenderContext, Voice, render_score


@pytest.mark.parametrize("sr", [16000, 44100, 48000])
def test_bow_rise_level_and_leading_silence(sr):
    t = np.arange(round(sr*1.3))/sr
    wave = np.sin(2*np.pi*200*t)*np.minimum(t/.4, 1.)
    a, ms = bow_rise(wave, sr)
    b, delayed = bow_rise(np.pad(wave, (sr//10, 0))*.3, sr)
    assert 168 <= ms <= 185 and ms == delayed
    np.testing.assert_allclose(a, b, atol=.01)
    for bad in (wave[:sr], wave*0., wave*np.nan):
        with pytest.raises(ValueError):
            bow_rise(bad, sr)


def test_upper_resonance_crosses_into_thumb_position_in_one_stroke():
    from dataclasses import replace

    from notes.engine import build_instrument

    base = Cello.sostenuto(vibrato=0., bow_noise=0., bridge_presence=1.)
    tuned = replace(base, upper_resonance=1.)
    assert 'upper_resonance' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, np.nan, -.1, 1.1):
        with pytest.raises(ValueError, match='upper_resonance'):
            replace(base, upper_resonance=bad)
    v = Voice(440.*np.exp2(-5./12.), 64, 1., .65,
              dict(bow_points=((.36, 0., .65), (.44, 12., .65))))
    x, y = [m.voice(v, RenderContext(24000, 60.), np.random.default_rng(42)) for m in (base, tuned)]
    np.testing.assert_array_equal(x[:8000], y[:8000])
    a, b = [abs(np.fft.rfft(z[14400:22800]*np.hanning(8400), 24000)) for z in (x, y)]
    assert b[1980]/b[660] > 2.*a[1980]/a[660]
    assert .8 < np.std(y[14400:22800])/np.std(x[14400:22800]) < 1.2


def test_bridge_presence_tracks_register_and_preserves_level():
    from dataclasses import replace

    from notes.engine import build_instrument

    base = Cello.sostenuto(vibrato=0., bow_noise=0.)
    tuned = replace(base, bridge_presence=1.)
    assert 'bridge_presence' not in base.to_spec()
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (True, np.nan, -.1, 1.1):
        with pytest.raises(ValueError, match='bridge_presence'):
            replace(base, bridge_presence=bad)
    for pitch in (48, 69):
        v = Voice(440*2**((pitch-69)/12), pitch, 1., .65, {})
        x, y = [m.voice(v, RenderContext(24000, 60.), np.random.default_rng(42)) for m in (base, tuned)]
        if pitch == 69:
            np.testing.assert_array_equal(x, y)
        else:
            assert .9 < np.std(y)/np.std(x) < 1.1
            a, b = [abs(np.fft.rfft(z[:24000]*np.hanning(24000))) for z in (x, y)]
            assert np.linalg.norm(b[2400:4200]) > 1.6*np.linalg.norm(a[2400:4200])


def test_bow_build_respects_legato_and_release():
    def sound(amount, **params):
        v = Voice(130.81, 48, 1.3, .65, params)
        return Cello.arco(bow_build=amount).voice(v, RenderContext(16000, 60.), np.random.default_rng(42))

    a, b = sound(0.), sound(1.)
    assert np.linalg.norm(a[:1600]) > np.linalg.norm(b[:1600])*2
    np.testing.assert_array_equal(a[16000:], b[16000:])
    np.testing.assert_array_equal(a, sound(1., bow_build=0.))
    np.testing.assert_array_equal(sound(0., legato=True), sound(1., legato=True))
    assert "bow_build" not in Cello.arco().to_spec()
    with pytest.raises(ValueError):
        Cello(bow_build=1.)
    with pytest.raises(ValueError):
        Cello.arco(bow_build=np.nan)


def play(amount, dur=1.0, legato=False):
    v = Voice(130.81, 48, dur, 0.65, {"legato": legato})
    return Cello.stopped(bow_onset=amount).voice(v, RenderContext(16000, 60.0), np.random.default_rng(42))


def test_cello_start():
    assert "bow_onset" not in Cello().to_spec()
    for bad in (-1.0, 1.1, True, np.nan, "1"):
        with pytest.raises(ValueError):
            Cello(bow_onset=bad)
    np.testing.assert_array_equal(play(0.0, legato=True), play(1.0, legato=True))
    a, b = play(0.0), play(1.0)
    assert np.linalg.norm(b[1600:3200]) < np.linalg.norm(a[1600:3200])
    assert np.linalg.norm(b[:400]) > np.linalg.norm(a[:400])
    for dur in (0.001, 0.02, 0.15, 0.46):
        x = play(1.0, dur)
        assert np.isfinite(x).all() and x[-1] == 0


def test_cello_slur_onset_roundtrip():
    line = cat([Note(49, 0.6, 0.7), Note(52, 0.4, 0.6)]).slur("phrase")
    s = Song(Track("low", Cello.chamber(bow_onset=0.85))(line), bpm=110, sample_rate=16000).compile()
    assert s.tracks[0].instrument["bow_onset"] == 0.85
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_end_of_bow_preserves_attack_and_register(rate):
    def sound(amount, dur=1.0, velocity=0.65):
        cello = Cello.stopped(bow_release=amount, release=0.82, bow_onset=1.0, vibrato=0.08)
        v = Voice(130.81, 48, dur, velocity, {})
        return cello.voice(v, RenderContext(rate, 90.0), np.random.default_rng(42))

    before = sound(0.0)
    after = sound(1.0)
    np.testing.assert_array_equal(before[: int(0.69 * rate)], after[: int(0.69 * rate)])
    assert np.linalg.norm(after[int(1.55 * rate) :]) > np.linalg.norm(before[int(1.55 * rate) :])
    assert not sound(1.0, velocity=0.0).any()
    for dur in (0.001, 0.02, 0.1, 0.4):
        y = sound(0.65, dur)
        assert np.isfinite(y).all() and y[-1] == 0.0


def test_cello_release_and_chamber_slur_roundtrip():
    assert "bow_release" not in Cello().to_spec()
    for bad in (-1.0, 1.1, True, np.nan, "1"):
        with pytest.raises(ValueError):
            Cello(bow_release=bad)
    m = cat([Note(49, 0.6, 0.7), Note(52, 0.4, 0.6)]).slur("phrase")
    s = Song(Track("low", Cello.chamber(bow_release=1.0, release=0.82))(m), sample_rate=16000).compile()
    assert s.tracks[0].instrument["bow_release"] == 1.0
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)
