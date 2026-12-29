import numpy as np
import pytest
from notes import Cello, Note, Rest, Song, Track, Violin, cat
from notes.engine import RenderContext, Voice, render_score
from notes.engine.bow_phrase import bow_curves, bow_phrases, bow_response, response_gains
from notes.ir import Score
from notes.performance import read_midi_performance


@pytest.mark.parametrize("instrument", [Violin.concert(), Cello.arco()])
def test_finger_change_is_local_to_incoming_note(instrument):
    a = Note(60, 1)
    b = Note(65, 1).finger_change(transition=.4, dip_db=4., dip_time=.25)
    c = Note(62, 1).finger_change(transition=.02)
    line = cat(a, b, c, a).slur(transition=.06, dip_db=2.)
    score = Song(Track('part', instrument)(line), bpm=60, sample_rate=16000).compile()
    single, = bow_phrases(score.events, score.tempo_map())
    np.testing.assert_allclose(np.array(single.param('bow_points'))[:, 0], [.8, 1.2, 1.99, 2.01, 2.97, 3.03])
    np.testing.assert_allclose(single.param('_bow_dips'), [(1., .125, 4.), (3., .07, 2.)])
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


def test_finger_change_handles_rests_turns_and_bad_input():
    a = Note(60, .2)
    b = Note(65, .2).finger_change(transition=.6, dip_db=4.)
    line = cat(b, a, Rest(.1), a, b.rebow(), a, b).slur()
    score = Song(Track('part', Violin())(line), bpm=60).compile()
    left, right = bow_phrases(score.events, score.tempo_map())
    assert left.param('_bow_dips') is None
    assert len(right.param('_bow_turns')) == 1
    np.testing.assert_allclose(np.array(right.param('bow_points'))[:, 0], [.195, .205, .3775, .4225, .52, .68])
    np.testing.assert_allclose(right.param('_bow_dips'), [(.6, .07, 4.)])
    for bad in (True, 0., 1.5, np.nan):
        with pytest.raises(ValueError, match="finger_change"):
            a.finger_change(transition=bad)


def test_continuous_bow_keeps_score_and_midi_with_tempo_change(tmp_path):
    phrase = cat(Note(55, 1, .4), Note(62, 1, .8), Note(60, 1, .6), Rest(.5), Note(57, 1)).slur()
    song = Song(Track('violin', Violin())(phrase), sample_rate=16000, tempo=[(0, 60), (1, 120)])
    score = song.compile()
    joined = bow_phrases(score.events, score.tempo_map())
    assert len(joined) == 2 and joined[0].dur == 3 and joined[1].time == 3.5
    params = dict(joined[0].params)
    offsets, touch = bow_curves(params['bow_points'], np.array([0., 1., 1.3, 1.5, 1.8]))
    np.testing.assert_allclose(offsets, [0., 3.5, 7., 6., 5.])
    np.testing.assert_allclose(touch, [.4, .6, .8, .7, .6])
    path = tmp_path/'bow.mid'
    song.export_midi(path)
    notes = read_midi_performance(path).notes
    assert [n.pitch for n in notes] == [55, 62, 60, 57]
    np.testing.assert_allclose([n.onset for n in notes], [0., 1., 1.5, 2.25], atol=.002)
    np.testing.assert_array_equal(render_score(score).audio, render_score(Score.from_json(score.to_json())).audio)


def test_repeated_pitch_uses_one_envelope_and_no_restart():
    kit = Cello(vibrato=0., bow_noise=0.)
    phrase = (Note(48, .5) + Note(48, .5)).slur()
    track = Track('cello', kit)
    score = Song(track(phrase), bpm=60, sample_rate=16000, loudness=None).compile()
    x = render_score(score).audio[0]
    rms = lambda y: np.sqrt(np.mean(y*y))  # noqa: E731
    assert .9 < rms(x[7800:8200])/rms(x[7100:7500]) < 1.1
    assert len(score.events) == 2


def test_moving_body_reaches_destination_timbre_without_future_pitch_leak():
    ctx = RenderContext(16000, 60)
    source = Violin(vibrato=0., bow_noise=0.)

    def render(end):
        controls = {'bow_points': ((.48, 0., .4), (.52, end, .8))}
        return source.voice(Voice(220., 57., 1., .4, controls), ctx, np.random.default_rng(42))

    x = render(12.)
    np.testing.assert_array_equal(x[:7000], render(24.)[:7000])
    steady = source.voice(Voice(440., 69., 1., .8, {}), ctx, np.random.default_rng(42))

    def shape(wave):
        y = wave[10000:14000]
        spectrum = abs(np.fft.rfft(y*np.hanning(y.size)))
        return spectrum[110:1101:110]/spectrum[110]

    np.testing.assert_allclose(shape(x), shape(steady), rtol=.002)


def test_ambiguous_slurs_fail_instead_of_dropping_controls():
    track = Track('violin', Violin())
    for pair in [(Note(60, 1) | Note(64, 1)), (Note(60, 1) + Note(64, 1).param(pressure=.4)),
                 (Note(60, 1) + Note(64, 1)).bend(1.)]:
        with pytest.raises(ValueError, match='bow'):
            render_score(Song(track(pair.slur())).compile())


def test_response_tracks_velocity_and_pitch_and_returns_to_original_outside():
    rows = bow_response([[60, .4, 8], [56, .3, -6], [56, .7, 6]])
    gains = response_gains(rows, np.array([52., 56., 58., 60., 62., 64.]), np.full(6, .5))
    np.testing.assert_allclose(20*np.log10(gains[:, 0]), [0., 0., 4., 8., 4., 0.], atol=1e-12)
    with pytest.raises(ValueError, match='duplicate'):
        Violin(bow_response=rows+rows)
    with pytest.raises(ValueError, match='bow_response'):
        Cello(bow_response=[[55, .4, np.nan]])


def test_slur_moves_harmonic_balance_without_changing_the_noise_stream():
    plain = Violin(vibrato=0., bow_noise=0.)
    voiced = Violin(vibrato=0., bow_noise=0., bow_response=[[57, .5, 0., 0.], [69, .5, 0., -12.]])
    path = Voice(220., 57., 1., .5, {'bow_points': ((.48, 0., .5), (.52, 12., .5))})
    a, b = np.random.default_rng(42), np.random.default_rng(42)
    x, y = plain.voice(path, RenderContext(16000, 60), a), voiced.voice(path, RenderContext(16000, 60), b)
    assert a.bit_generator.state == b.bit_generator.state
    np.testing.assert_allclose(x[:7000], y[:7000], atol=1e-12)
    spectra = [abs(np.fft.rfft(sig[10000:14000]*np.hanning(4000))) for sig in (x, y)]
    assert 20*np.log10(spectra[1][220]/spectra[0][220]) == pytest.approx(-12., abs=.01)


def test_finger_change_dip_is_local_and_preserves_repeated_notes():
    line = cat(Note(57, .5), Note(62, .5), Note(62, .5))
    track = Track('v', Violin(vibrato=0.))

    def render(depth):
        phrase = line.slur(transition=.01, dip_time=.14, dip_db=depth)
        ir = Song(track(phrase), sample_rate=16000, loudness=None, bpm=60).compile()
        return render_score(Score.from_json(ir.to_json())).audio[0]

    base, changed = render(0.), render(6.)
    np.testing.assert_array_equal(base[:6800], changed[:6800])
    np.testing.assert_array_equal(base[9200:], changed[9200:])
    assert np.linalg.norm(changed[7990:8010])/np.linalg.norm(base[7990:8010]) == pytest.approx(10**(-6/20), abs=.001)
    with pytest.raises(ValueError, match='dip_db'):
        line.slur(dip_db=-3)
    with pytest.raises(ValueError, match='dip_time'):
        line.slur(dip_time=np.nan)


def test_long_glide_keeps_a_plateau_on_short_intervening_notes():
    line = cat(Note(60, 1), Note(67, .1), Note(62, 1)).slur(transition=.4)
    score = Song(Track('v', Violin())(line), bpm=60).compile()
    event, = bow_phrases(score.events, score.tempo_map())
    points = event.param('bow_points')
    np.testing.assert_allclose([row[0] for row in points], [.96, 1.04, 1.06, 1.14])
    with pytest.raises(ValueError, match='transition'):
        line.slur(transition=1.1)
