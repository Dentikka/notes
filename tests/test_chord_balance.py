import numpy as np
import pytest
from notes.ears import chord_balance

SR = 24000


def chord():
    t = np.arange(SR)/SR
    frequencies = np.array([146.83, 220., 277.18])
    voices = np.sin(2*np.pi*frequencies[:, None]*t)
    return frequencies, voices


def test_relative_string_levels_and_scale():
    pitches, parts = chord()
    gains = np.array([.5, 1., 1.4])
    ref = gains@parts
    target = 20.*np.log10(gains/np.sqrt(np.mean(gains*gains)))
    a = chord_balance(ref, parts, SR, pitches)
    b = chord_balance(ref*3., parts*.15, SR, pitches)
    np.testing.assert_allclose(a.gain_db, target, atol=.01)
    np.testing.assert_allclose(a.gain_db, b.gain_db, atol=1e-8)
    assert a.residual < 1e-6 and not any(a.clipped)


def test_late_audio_does_not_influence_estimates():
    pitches, parts = chord()
    ref = parts.sum(0)
    old = chord_balance(ref, parts, SR, pitches)
    ref[SR//2:] = 300.
    parts[:, SR//2:] = 0.
    assert old == chord_balance(ref, parts, SR, pitches)


def test_limits_and_cross_talk():
    f, voices = chord()
    voices[0] += .4*voices[1]
    ref = np.array([.01, .8, 1.2])@voices
    result = chord_balance(ref, voices, SR, f, limit_db=6.)
    assert result.clipped[0] and result.gain_db[0] == -6.
    assert all(abs(q) <= 6. for q in result.gain_db)


@pytest.mark.parametrize('bad', ['unison','mono','length','zero','silent','nan','rate','frequency','limit','window'])
def test_bad_chord_input(bad):
    f, voices = chord()
    ref = voices.sum(0)
    if bad == 'unison':
        f[1] = f[0]
    elif bad == 'mono':
        voices = voices[0]
    elif bad == 'length':
        ref = ref[:-1]
    elif bad == 'zero':
        ref[:] = 0.
    elif bad == 'silent':
        voices[0] = 0.
    elif bad == 'nan':
        ref[0] = np.nan
    elif bad == 'frequency':
        f[0] = 8.
    kwargs = dict(limit_db=32.) if bad == 'limit' else dict(window=(.2, .22)) if bad == 'window' else {}
    with pytest.raises(ValueError):
        chord_balance(ref, voices, 4000 if bad == 'rate' else SR, f, **kwargs)
