import numpy as np
import pytest
from notes import SingleCoilGuitar
from notes.ears.pickup_match import rank_pickups
from notes.engine import RenderContext, Voice
from notes.engine.coil import OPEN


def test_pickup_selection_ignores_gain_and_repeated_takes():
    models = {k: SingleCoilGuitar.dual_pick(amplified=False, bridge_only=k == "bridge")
              for k in ("both", "bridge")}
    notes = []
    ctx = RenderContext(24000, 90)
    for w in [1, 3, 5]:
        key = OPEN[w-1]+3
        v = Voice(440*2**((key-69)/12), key, .85, .75, dict(string=w))
        rng = np.random.default_rng(128+31*w+3)
        m = models["both"]
        x = m.inserts()[0].process(m.voice(v, ctx, rng)[None], ctx)[0]
        notes.append((w, 3, .75, -2.*x))
    result = rank_pickups(notes+[notes[0]]*2, 24000, models)
    assert result[0].name == "both" and result[0].positions == 3
    assert result[0].error_db < 1.e-6 < result[1].error_db
    for bad in (notes[:1]*3, [(7, 3, .75, x)], [(1, 3, .75, np.zeros_like(x))]):
        with pytest.raises(ValueError):
            rank_pickups(bad, 24000, models)
    with pytest.raises(ValueError, match="unamplified"):
        rank_pickups(notes, 24000, dict(models, amp=SingleCoilGuitar.dual_pick()))
