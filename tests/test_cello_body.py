from dataclasses import replace

import numpy as np
import pytest
from notes import Cello
from notes.ears import CelloReference, compare_cello_bodies
from notes.engine import RenderContext, Voice
from scipy.signal import resample_poly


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
