from fractions import Fraction

import numpy as np
import pytest
from notes import Cello, Note, Rest, Score, Song, Track, Violin, cat
from notes.ears import bow_pause
from notes.engine import build_instrument, render_score
from notes.engine.bow_phrase import bow_phrases
from notes.engine.bow_turn import speed_fraction, turn_curves
from notes.engine.cello_contact import response_table
from notes.export.midi import write_midi


def scores(phrase, inst, rate=24000):
    return Song(Track('bow', inst)(phrase), bpm=60., sample_rate=rate, seed=64, loudness=None).compile()


def test_motion_envelopes_and_signed_phase():
    times = np.arange(6001)/1000.
    drive, ring, friction = turn_curves([(1., .20, .1, -20., 0.), (3., .1, .2, -10., .4)], times)
    assert np.all(drive[:800] == 1.)
    assert np.all(drive[1100:2700] == -1.)
    assert np.all(drive[3400:] == 1.)
    assert drive[1000] == 0. and ring[1000] == pytest.approx(.1)
    assert friction[1000] == pytest.approx(.34)
    assert np.all(drive[2800:3201] == 0.)
    assert ring[2800] < -.3 and abs(ring[3199]) < .003
    assert np.all(np.diff(drive[800:1100]) <= 0.) and np.all(np.diff(drive[2700:3400]) >= 0.)
    assert np.all(drive**2+ring**2 <= 1.+1.e-14)
    for stop in (True, False):
        v = speed_fraction(np.linspace(-.1, 1.1, 1000), stop)
        assert v[0] == 0. and v[-1] == 1. and np.all(np.diff(v) >= 0.)


@pytest.mark.parametrize("instrument", [Cello(), Violin()])
def test_rebow_inherits_nearest_named_slur(instrument):
    a = Note(62, 1)
    turn = a.rebow()
    line = (a + turn + a).slur("inner").slur("outer")
    score = scores(line, instrument)
    explicit = scores((a + a.rebow("inner") + a).slur("inner").slur("outer"), instrument)
    assert score.events == explicit.events
    phrase, = bow_phrases(score.events_of("bow"), score.tempo_map())
    assert len(phrase.param("_bow_turns")) == 1
    # Reuse the same subtree with a different surrounding group and after a rest.
    score = scores(turn + Rest(1) + turn.slur("next") + a.rebow("bow").slur("next"), instrument)
    assert [e.param("bow_group") for e in score.events] == ["bow", "next", "bow"]
    assert scores(a.slur("first").rebow(), instrument).events[0].param("bow_group") == "first"


@pytest.mark.parametrize("instrument", [Violin.concert(), Cello.stopped()])
def test_damping_is_local_to_bow_turns(instrument):
    phrase = (Note(62, .5) + Note(64, .5).rebow()).slur("solo")

    def audio(line):
        return render_score(scores(line, instrument)).audio

    dry = audio(phrase)
    assert np.array_equal(dry, audio(phrase.param(bow_turn_damping=0.)))
    wet = audio(phrase.param(bow_turn_damping=1.))
    assert np.array_equal(dry[:, :9000], wet[:, :9000])
    assert np.array_equal(dry[:, 15000:], wet[:, 15000:])
    assert np.max(np.abs(wet-dry)) > 1.e-6
    with pytest.raises(ValueError, match="bow_turn_damping"):
        audio(phrase.param(bow_turn_damping=1.1))


def test_selective_turn_inside_slur(tmp_path):
    a, b, c = Note(62, 1), Note(62, 1), Note(67, 1)
    phrase = (a+b.rebow(brake=.08, recovery=.12)+c).slur(transition=.018, dip_db=4.)
    s = Song(Track('v', Violin())(phrase), tempo=[(0, 100.), (1, 80.)], sample_rate=16000).compile()
    baseline = Song(Track('v', Violin())(a+b+c), tempo=s.tempo, sample_rate=16000).compile()
    events = bow_phrases(s.events, s.tempo_map())
    assert len(s.events) == 3 and len(events) == 1
    assert events[0].param('_bow_turns') == ((.60, .08, .12, -15., 0.),)
    assert events[0].param('_bow_dips')[0][0] == pytest.approx(1.35)
    assert write_midi(s, tmp_path/'s.mid').read_bytes() == write_midi(baseline, tmp_path/'base.mid').read_bytes()
    np.testing.assert_array_equal(render_score(s).audio, render_score(Score.from_json(s.to_json())).audio)


def test_rapid_turns_and_no_turn_across_rest():
    a = Note(57, Fraction(1, 30))
    s = scores(cat(a, a, a, Rest(.4), a, a).rebow(pause=.56), Cello())
    events = bow_phrases(s.events, s.tempo_map())
    assert len(events) == 2
    assert [len(e.param('_bow_turns')) for e in events] == [2, 1]
    for e in events:
        for center, brake, recovery, _, pause in e.param('_bow_turns'):
            assert 0. < center-pause/2.-brake < center+pause/2.+recovery < e.dur
    assert np.isfinite(render_score(s).audio).all()


@pytest.mark.parametrize('rate', [8000, 22050, 44100, 48000])
@pytest.mark.parametrize('inst', [Violin(vibrato=0., bow_noise=0.), Cello(vibrato=0., bow_noise=0.)])
def test_repeated_pitch_maintains_vibration_and_grid(rate, inst):
    pair = Note(57, .6) + Note(57, .6)
    w, y, gap = [render_score(scores(phrase, inst, rate)).audio[0]
                 for phrase in [pair.slur(), pair.rebow(), pair.rebow(pause=.25)]]
    n = round(.6*rate)
    r = round(.012*rate)
    assert np.std(gap[n-r:n+r]) < np.std(y[n-r:n+r])*.35
    assert .08 < np.std(y[n-r:n+r])/np.std(w[n-r:n+r]) < .3
    np.testing.assert_allclose(w[:n//2], y[:n//2], atol=1e-8)
    np.testing.assert_allclose(w[n+n//2:n*2], -y[n+n//2:n*2], atol=1e-8)


@pytest.mark.parametrize('key, value', [('brake', 0), ('brake', True), ('recovery', float('nan')),
                                        ('pause', -1.), ('pause', 1.01), ('residual_db', 5.), ('residual_db', -42.)])
def test_bad_arguments(key, value):
    with pytest.raises(ValueError):
        Note(60, 1).rebow(**{key: value})


def test_invalid_or_overlapping_reversals():
    with pytest.raises(ValueError):
        Note(60, 1).rebow('')
    with pytest.raises(ValueError):
        turn_curves([(1., .3, .3, -15., 0.), (1.3, .3, .3, -15., 0.)], np.arange(0.,2.,.001))
    with pytest.raises(ValueError):
        render_score(scores((Note(60, 1)|Note(62, 1)).rebow(), Violin()))
    with pytest.raises(ValueError):
        render_score(scores((Note(60, 1)+Note(62, 1).param(bow_turn=(1.,))).slur(), Violin()))


@pytest.mark.parametrize('rate', [16000, 44100, 48000])
def test_pause_measurement(rate):
    x = np.sin(np.arange(rate)*2*np.pi*440/rate)
    x[round(.4*rate):round(.64*rate)] *= .04
    for gain in [1., .01]:
        assert .16 < bow_pause(x*gain, rate, start=.28, end=.73) < .22
    with pytest.raises(ValueError):
        bow_pause(x*0., rate, start=.28, end=.73)
    with pytest.raises(ValueError):
        bow_pause(x, rate, start=.03, end=.6)


def test_cello_responses_and_controls():
    g = Cello.open_strings(bow_position=-1., bow_speed=.33)
    assert build_instrument(g.to_spec()) == g
    assert len(g.bow_response) == 12 and len(g.bow_response[0]) == 82
    assert g.bow_response == response_table(-1., .33)
    phrase = cat(Note(36, .34, .6), Note(43, .32, .68), Note(50, .44, .75)).rebow()
    s = scores(phrase, g)
    z = render_score(s).audio
    np.testing.assert_array_equal(z, render_score(Score.from_json(s.to_json())).audio)
    assert np.isfinite(z).all() and np.std(z) > .001
    fast = render_score(scores(phrase, Cello.open_strings(bow_speed=1., bow_position=-1.))).audio
    assert np.std(fast) > np.std(z)
    assert Cello().bow_response == ()


@pytest.mark.parametrize('v', [1.01, -1.1, np.inf, np.nan, True, None, 'slow'])
def test_bad_position_or_speed(v):
    with pytest.raises(ValueError):
        Cello.open_strings(bow_position=v)
    with pytest.raises(ValueError):
        Cello.open_strings(bow_speed=v)


def test_stopped_body_is_resolved_and_works_through_tempo_and_reversals():
    g = Cello.stopped(vibrato=.085)
    assert build_instrument(g.to_spec()) == g
    assert g.bow_response[0][0] == 36 and g.bow_response[-1][0] == 69
    assert np.max(abs(np.asarray(g.bow_response)[:, 2:])) <= 18.
    music = (Note(39, .5)+Note(52, .75).rebow()+Note(61, .65)).slur()
    song = Song(Track('c', g)(music), tempo=[(0, 100.), (.5, 120.)], sample_rate=16000)
    score = song.compile()
    y = render_score(score).audio
    assert np.std(y) > .005 and np.isfinite(y).all()
    np.testing.assert_array_equal(y, render_score(Score.from_json(score.to_json())).audio)
    assert Cello().bow_response == ()
