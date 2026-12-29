import json
from dataclasses import replace

import numpy as np
import pytest
from notes import ElectricGuitar, Note, PedalDrive, SingleCoilGuitar, Song, Track
from notes.engine import RenderContext, Voice, build_instrument, render_score
from notes.engine.coil import OPEN, STIFFNESS, mode_parameters
from notes.engine.instruments.single_coil import _PARAMS, _late_loss
from notes.ir import Score


def pluck(g, pitch=45, dur=.8, seed=13, vel=.75, sr=24000, **params):
    v = Voice(440*2**((pitch-69)/12), pitch, dur, vel, params)
    return g.voice(v, RenderContext(sr, 60), np.random.default_rng(seed))


def test_flatwound_bloom():
    g = SingleCoilGuitar.flatwound(amplified=False)
    assert 'flatwound_bloom' not in g.to_spec()
    tuned = replace(g, flatwound_bloom=1.)
    assert build_instrument(tuned.to_spec()) == tuned
    for bad in (-.1, 1.1, np.nan, True):
        with pytest.raises(ValueError, match='flatwound_bloom'):
            replace(g, flatwound_bloom=bad)
    with pytest.raises(ValueError, match='flatwound_bloom'):
        SingleCoilGuitar(flatwound_bloom=.5)
    for i, pitch in enumerate(OPEN, 1):
        a, b = [pluck(inst, pitch, string=i) for inst in (g, tuned)]
        assert np.isfinite(b).all()
        assert np.linalg.norm(np.diff(b[1200:4800])) > np.linalg.norm(np.diff(a[1200:4800]))
        np.testing.assert_array_equal(a[15000:], b[15000:])
    np.testing.assert_array_equal(pluck(g, legato=True), pluck(tuned, legato=True))


@pytest.mark.parametrize('rate', [8000, 22050, 44100, 48000, 96000])
@pytest.mark.parametrize('pickup', ['neck', 'bridge', 'middle'])
def test_sweep(rate, pickup):
    g = SingleCoilGuitar(pickup=pickup)
    for i, pitch in enumerate(OPEN):
        for fret in (0, 12, 22):
            y = pluck(g, pitch+fret, dur=.05, sr=rate, string=i+1, slide=-1., vibrato=.2)
            assert len(y) == round(.05*rate)+round(.06*rate)
            assert np.isfinite(y).all() and np.std(y) > .001
            assert np.max(abs(y[-3:])) < .1


def test_spread_and_fret_move_spectral_notch():
    g = SingleCoilGuitar(pickup='neck', pitch_attack=0., polarization=0., pick_noise=0.)
    # Near the open string quarter point the fourth mode is attenuated.
    # An octave up the same position is close to the middle of the string.
    def contrast(fret):
        x = pluck(g, 45+fret, string=5)
        spec = abs(np.fft.rfft(x[:4800]*np.hanning(4800)))
        j = 22*2**(fret//12)
        return spec[2*j]/spec[3*j], spec[4*j]/spec[3*j]

    a, b = contrast(0), contrast(12)
    assert a[0] > b[0]*2 and a[1] < 1.
    assert not np.array_equal(pluck(g, 55, string=3), pluck(g, 55, string=4))


def test_dispersion_is_in_tune_and_follows_string():
    g = SingleCoilGuitar(pitch_attack=0., polarization=0., pick_noise=0.)
    x = pluck(g, 55, dur=1., string=3)
    f = 440*2**((55-69)/12)
    spec = abs(np.fft.rfft(x[:24000], n=96000))
    for k in (1, 2, 3, 5):
        expected = f*k*np.sqrt((1+STIFFNESS[2]*k*k)/(1+STIFFNESS[2]))
        pos = round(4*expected)
        assert abs(np.argmax(spec[pos-12:pos+13])-12) <= 2


def test_attack_and_sustain_are_independent():
    g = SingleCoilGuitar(polarization=0.)
    normal = pluck(g, dur=1.8)
    softer = pluck(replace(g, attack_colour=0.), dur=1.8)
    short = pluck(replace(g, sustain=.42), dur=1.8)
    assert np.std(softer[:1000]) < np.std(normal[:1000])*.85
    assert np.std(short[-8000:]) < np.std(normal[-8000:])*.6
    np.testing.assert_allclose(softer[-8000:], normal[-8000:], atol=1e-8)
    assert not pluck(g, vel=0.).any()
    assert np.std(pluck(g, legato=True)[:1000]) < np.std(softer[:1000])


def test_mode_power_and_losses_finite_for_the_entire_fretboard():
    h = np.arange(1., 41.)
    for index, note in enumerate(OPEN):
        for coil in range(3):
            r = 2.**(np.arange(25.)[:, None]/12.)
            hz = 440.*2**((note-69)/12)*r
            db, loss, lift, tau = mode_parameters(_PARAMS, index, coil, r, h, hz)
            assert np.isfinite(db).all() and np.isfinite(loss).all()
            assert np.all(np.diff(loss, axis=1) > 0) and np.min(loss) > 0 and np.min(lift) > 0 and tau > 0


def test_pick_contact_and_seed():
    g = SingleCoilGuitar()
    a = pluck(g, pick_position=.095, pick_hardness=.5)
    np.testing.assert_array_equal(a, pluck(replace(g, pick_position=.095, pick_hardness=.5)))
    assert not np.array_equal(a, pluck(g))
    assert not np.array_equal(a, pluck(g, seed=311, pick_position=.095, pick_hardness=.5))
    assert not np.array_equal(pluck(g), pluck(g, bend=2., vibrato=.22))


def test_fret_damping_preserves_first_800_ms_and_gate():
    g = SingleCoilGuitar()
    for pitch, string, faster in [(45, 5, False), (57, 5, True), (65, 1, False), (77, 1, True)]:
        before = pluck(g, pitch, dur=2., string=string)
        after = pluck(replace(g, fret_damping=1.), pitch, dur=2., string=string)
        np.testing.assert_array_equal(before[:19201], after[:19201])
        assert len(after) == len(before)
        ratio = np.linalg.norm(after[28800:])/np.linalg.norm(before[28800:])
        assert ratio < .95 if faster else ratio > 1.05
    with pytest.raises(ValueError):
        SingleCoilGuitar(fret_damping=1.01)


def test_late_damping_is_passive_and_bounded():
    for i, pitch in enumerate(OPEN):
        for fret in range(25):
            ratio = 2.**(fret/12.)
            hz = 440.*2**((pitch+fret-69)/12.)
            _, loss, _, _ = mode_parameters(_PARAMS, i, 0, ratio, np.array([1.]), hz)
            rate = np.diff(_late_loss(np.array([1., 2.]), i, 1./ratio))
            assert (loss+rate).item() > 0.
    t = np.linspace(0., 10., 200)
    np.testing.assert_allclose(_late_loss(t, 3, 2**(-14/12)), _late_loss(t, 3, .25))


def test_wire_contact_tracks_wound_strings_and_dies_before_sustain():
    g = SingleCoilGuitar(pitch_attack=0., pick_noise=0.)
    def edge(pitch, string, contact, legato=False):
        x = pluck(g, pitch, string=string, contact=contact, legato=legato)
        return x

    for pitch, index in [(40, 6), (45, 5)]:
        x, y = edge(pitch, index, 1.), edge(pitch, index, 0.)
        def band(z):
            return np.linalg.norm(np.fft.rfft(z[:2400]*np.hanning(2400))[250:600])
        assert band(x) > 2*band(y)
        assert np.std((x-y)[12000:]) < np.std((x-y)[:2400])*.002
        np.testing.assert_array_equal(edge(pitch, index, 1., True), edge(pitch, index, 0., True))
    np.testing.assert_array_equal(edge(64, 1, 1.), edge(64, 1, 0.))


def test_existing_palm_contact_waveform():
    g = SingleCoilGuitar()
    ref = ElectricGuitar(amplified=False, fretting=True, level=.30, pickup_position=.06, pickup_width=.04)
    params = dict(string=6, palm_mute=True, mute_decay=1.2, mute_loss_tilt=.18, mute_rise=.017)
    np.testing.assert_array_equal(pluck(g, **params), pluck(ref, **params))


def test_pedal_order_round_trip_and_repluck():
    stage = PedalDrive.preset('overdrive')
    g = SingleCoilGuitar(drive_stage=stage)
    assert build_instrument(json.loads(json.dumps(g.to_spec()))) == g
    assert g.inserts()[1] == stage
    assert replace(g, amplified=False).inserts() == g.inserts()[:1]
    assert g.choke_group_for(50, {'string': 5}) == g.choke_group_for(48, {'string': 5})
    assert g.choke_group_for(50, {'string': 5}) != g.choke_group_for(50, {'string': 4})
    assert replace(g, damp_replucks=False).choke_group_for(50, {'string': 5}) is None
    phrase = Note(45, .45).param(string=5) | Note(52, .47).param(string=4).shift(.025)
    score = Song(Track('power', g)(phrase), bpm=60, sample_rate=24000, seed=42).compile()
    y = render_score(score).audio
    np.testing.assert_array_equal(y, render_score(Score.from_json(score.to_json())).audio)
    assert abs(y).max() > .1


@pytest.mark.parametrize('kwargs', [dict(pickup='x'), dict(attack_colour=-.1), dict(polarization=2),
                                    dict(sustain=0.), dict(pick_hardness=np.nan), dict(pick_position=0.),
                                    dict(pickup_position=True), dict(level=np.inf), dict(drive_stage={'type': 'eq'})])
def test_bad_controls(kwargs):
    with pytest.raises(ValueError):
        SingleCoilGuitar(**kwargs)


@pytest.mark.parametrize('kwargs', [dict(string=True), dict(string=7), dict(stiffness=np.nan),
                                    dict(pick_position=0), dict(mute_decay=1.), dict(pick_hardness=1.4)])
def test_bad_note(kwargs):
    with pytest.raises(ValueError):
        pluck(SingleCoilGuitar(), **kwargs)
