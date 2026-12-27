import hashlib
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from notes import Note, PickupLayout, SingleCoilGuitar, Song, Track
from notes.engine import RenderContext, Voice, render_score
from notes.engine.coil import OPEN
from notes.ir import Score
from scipy.io import wavfile

NECK = PickupLayout(
    position=0.24,
    spacing=0.0,
    point=0.16,
    width=0.025,
    floor=0.22,
    follow=0.9,
    tilt=-1.0,
    roll=2.0,
    air=3.0,
    speed=1.0,
    damping=2.0,
    early=1.5,
)


@pytest.mark.parametrize(
    "param",
    [
        dict(position=0.06, spacing=0.22),
        dict(width=True),
        dict(point=np.nan),
        dict(tilt=24.0),
        dict(air=-35.0),
        dict(early=np.inf),
    ],
)
def test_bad_layout(param):
    with pytest.raises(ValueError):
        replace(NECK, **param)


@pytest.mark.parametrize("wide", [False, True])
def test_layout_serialization_and_extreme_positions(wide):
    g = SingleCoilGuitar.flex_pick(wide=wide, layout=asdict(NECK), amplified=False)
    assert g.layout == NECK
    assert "layout" not in SingleCoilGuitar.flex_pick().to_spec()
    without = replace(g, layout=None)
    for i, key in enumerate(OPEN):
        for fret in (0, 12, 20):
            pitch = key + fret
            v = Voice(440.0 * np.exp2((pitch - 69) / 12.0), pitch, 0.3, 0.67, dict(string=i + 1))
            ctx = RenderContext(16000, 60)
            wave = g.voice(v, ctx, np.random.default_rng(16))
            assert np.isfinite(wave).all() and np.max(abs(wave)) > 0.001
            old = without.voice(v, ctx, np.random.default_rng(16))
            assert not np.array_equal(old, wave)
    score = Song(Track("g", g)(Note(52, 0.4, 0.7).param(string=5).shift(0.25)), sample_rate=16000).compile()
    restored = Score.from_json(score.to_json())
    np.testing.assert_array_equal(render_score(score).audio, render_score(restored).audio)


def test_model_requires_compatible_layout_and_preserves_fingering():
    with pytest.raises(ValueError, match="layout"):
        SingleCoilGuitar.wide_pick(layout=NECK)
    with pytest.raises(ValueError, match="layout"):
        SingleCoilGuitar.flex_pick(layout={"unknown": 0})
    g = SingleCoilGuitar.flex_pick(layout=NECK)
    v = Voice(110.0, 45, 0.3, 0.72, dict(string=5))

    def act(p):
        return g.voice(replace(v, params=dict(v.params, **p)), RenderContext(22050, 60), np.random.default_rng(52))

    assert not np.array_equal(act({}), act(dict(pick_position=0.12)))
    assert not np.array_equal(act({}), act(dict(palm_mute=True)))


def test_layout_fit_rejects_repeated_inputs_and_unconfirmed_frets(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import pickup_layout_fit as tool

    invalid = [{"sha256": "bad"}] * 2
    with pytest.raises(ValueError, match="repeated"):
        tool.fit(invalid)
    with pytest.raises(ValueError, match="reused"):
        tool.ea.transfer(invalid, 919, 1, dict(sources=["bad"]))
    path = tmp_path / "a.wav"
    t = np.arange(44100) / 44100
    wavfile.write(path, 44100, (12200 * np.sin(2 * np.pi * 110 * t)).astype("int16"))
    r = dict(
        profile="test",
        layout_site="neck",
        wide=False,
        string=5,
        pitch=45,
        fret=0,
        path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    assert tool.ea.transfer_note(r)[0] == 21
    assert tool.ea.transfer_note(dict(r, pitch=50, fret=5)) is None
    with pytest.raises(ValueError, match="at least"):
        tool.fit([r])
