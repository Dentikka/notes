import numpy as np
import pytest
from notes import Cello, Note, Rest, Song, Track, Violin, cat
from notes.engine import RenderContext, Voice, render_score
from notes.engine.bow_phrase import bow_curves, bow_phrases
from notes.ir import Score
from notes.performance import read_midi_performance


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
