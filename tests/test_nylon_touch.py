import numpy as np
import pytest

from notes import ClassicalGuitar
from notes.ears import NylonTouch, nylon_touch
from notes.engine import RenderContext, Voice


def stroke(rate, technique="finger", vel=0.6):
    v = Voice(220.0, 57.0, 0.5, vel, dict(string=4, technique=technique))
    return ClassicalGuitar(width=0.0).voice(v, RenderContext(rate, 90.0), np.random.default_rng(12))


@pytest.mark.parametrize("rate", [24000, 44100, 48000, 96000])
def test_technique_estimation_is_level_invariant(rate):
    x = stroke(rate)
    direct = nylon_touch(x, rate)
    assert isinstance(direct, NylonTouch)
    q = nylon_touch(np.stack([x * 0.03, x * 0.1]), rate)
    assert q.params() == direct.params() and q.velocity == direct.velocity
    np.testing.assert_allclose(direct.bands_db, q.bands_db, atol=1.0e-8)
    a = nylon_touch(x, rate, pitch=57, string=4)
    b = nylon_touch(stroke(rate, "pick", 0.9), rate, pitch=57, string=4)
    assert a.technique == "finger" and b.technique == "pick"
    assert a.margin >= 0.0 and b.margin >= 0.0 and len(a.bands_db) == 9


def test_reject_bad_recording_or_position():
    x = stroke(48000)
    for y in (x[:9000], np.zeros_like(x), np.ones_like(x), np.stack([x, -x]), x * np.nan, np.pad(x, (14000, 0))):
        with pytest.raises(ValueError):
            nylon_touch(y, 48000)
    for bad in [
        dict(pitch=57),
        dict(string=3),
        dict(pitch=40, string=1),
        dict(string=False, pitch=64),
        dict(pitch=np.inf, string=6),
    ]:
        with pytest.raises(ValueError):
            nylon_touch(x, 48000, **bad)
    for sr in [True, 8000, -1]:
        with pytest.raises(ValueError):
            nylon_touch(x, sr)
