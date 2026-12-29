import json
from dataclasses import asdict

import numpy as np
import pytest
from notes import Song, SteelGuitar, Track, strum
from notes.ears.strum import fit_strum
from notes.ears.strum_direction import StrumDirection, fit_strum_direction

SR = 24000


def stroke(way, key):
    t = np.arange(SR)/SR
    y = np.zeros_like(t)
    keys = [key, key+7, key+12, key+16]
    for i, pitch in enumerate(keys if way == "down" else keys[::-1]):
        age = np.maximum(0., t-.05-i*.04)
        y += np.sin(2*np.pi*440*2**((pitch-69)/12)*age)*np.exp(-2.*age)
    return y


def test_direction_balances_examples_and_survives_roundtrip():
    rows = [(way, stroke(way, key)) for key in (43, 45, 47) for way in ("up", "down")]
    model = fit_strum_direction(rows, SR)
    replay = StrumDirection(**json.loads(json.dumps(asdict(model))))
    more = fit_strum_direction(rows+[row for row in rows if row[0] == "up"]*4, SR)
    for way in ("down", "up"):
        x = stroke(way, 46)
        assert replay.predict(x, SR) == way
        assert replay.predict(x, SR, min_margin=100.) is None
        assert more.score(x, SR) == pytest.approx(replay.score(x, SR))
        assert replay.score(np.stack((x, -x)), SR) == pytest.approx(replay.score(x*.02, SR))


def test_automatic_direction_controls_the_score():
    shape = (None, 0, 2, 2, 2, None)
    model = fit_strum_direction([(way, stroke(way, key)) for key in (43, 45, 47)
                                 for way in ("up", "down")], SR)
    x = stroke("up", 45)
    result = fit_strum(x, SR, shape, direction=model)
    phrase = strum(shape, dur=2., **result.options(96))
    events = Song(Track("test", SteelGuitar.concert())(phrase), bpm=96).compile().events
    assert [e.param("string") for e in events] == [2, 3, 4, 5]
    assert events[-1].time == result.spread(96)
    with pytest.raises(ValueError, match="ambiguous"):
        fit_strum(x, SR, shape, direction=model, min_margin=100.)


def test_invalid_training_and_audio():
    with pytest.raises(ValueError):
        fit_strum_direction([("down", stroke("down", 45))]*4, SR)
    with pytest.raises(ValueError):
        StrumDirection((1.,), 0.)
    for x in (np.zeros(SR), np.ones(24), np.full(SR, np.nan), np.ones((3, SR))):
        with pytest.raises(ValueError):
            fit_strum_direction([("up", x)], SR)
