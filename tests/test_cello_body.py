from dataclasses import replace

import numpy as np
import pytest
from notes import Cello
from notes.ears import CelloReference, compare_cello_bodies
from notes.engine import RenderContext, Voice, build_instrument
from scipy.signal import resample_poly


def test_bow_asymmetry_reshapes_peaks_without_detuning():
    sr = 24000
    base = Cello.arco(bow_texture=0., bow_noise=0., bow_onset=0., vibrato=0.)
    changed = replace(base, bow_asymmetry=1.)
    assert "bow_asymmetry" not in base.to_spec()
    assert build_instrument(changed.to_spec()) == changed
    for bad in (True, np.nan, -.1, 1.1):
        with pytest.raises(ValueError, match="bow_asymmetry"):
            replace(base, bow_asymmetry=bad)

    def render(model, **params):
        v = Voice(110., 45, 1.8, .65, params)
        return model.voice(v, RenderContext(sr, 60.), np.random.default_rng(42))

    a, b = render(base), render(changed)
    np.testing.assert_array_equal(a, render(changed, bow_asymmetry=0.))
    np.testing.assert_array_equal(b, render(base, bow_asymmetry=1.))
    a, b = a[sr//2:sr*3//2], b[sr//2:sr*3//2]
    assert np.max(abs(b)) > np.max(abs(a))
    harmonics = np.arange(110, 1101, 110)
    x, y = [abs(np.fft.rfft(z*np.hanning(sr)))[harmonics] for z in (a, b)]
    np.testing.assert_allclose(x, y, rtol=1.e-4)


@pytest.mark.parametrize("relative", [True, False])
def test_cello_body_match_is_gain_independent(relative):
    source = Cello.stopped(position_colour=1.0)
    voice = Voice(220.0, 57, 1.4, 0.65, dict(cello_string="D"))
    sound = replace(source, relative_strings=relative).voice(voice, RenderContext(24000, 90), np.random.default_rng(42))
    sample = sound[7200:19440]
    ref = CelloReference(sample, 24000, 57, "D", 0.65)
    other = replace(ref, audio=0.2 * resample_poly(sample, 2, 1), rate=48000)
    match = compare_cello_bodies(source, iter([ref, other]))
    assert match.count == 2
    assert match.relative_strings is relative
    assert min(match.absolute_db, match.relative_db) < 0.1
    assert max(match.absolute_db, match.relative_db) > 1.0
    assert not source.relative_strings


def test_cello_body_rejects_bad_references():
    source = Cello.stopped()
    ref = CelloReference(np.linspace(-0.2, 0.2, 12240), 24000, 60, "G", 0.6)
    with pytest.raises(ValueError):
        compare_cello_bodies(source, [])
    for fields in [
        dict(audio=np.zeros(12240)),
        dict(audio=np.ones(24480), rate=48000),
        dict(audio=np.ones((2, 12240))),
        dict(audio=np.full(12240, np.nan)),
        dict(audio=np.zeros(12240, dtype=np.int16)),
        dict(rate=16000),
        dict(pitch=27),
        dict(string="B"),
        dict(velocity=-0.1),
        dict(velocity=True),
    ]:
        with pytest.raises(ValueError):
            compare_cello_bodies(source, [replace(ref, **fields)])
