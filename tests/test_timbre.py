from dataclasses import replace

import numpy as np
import pytest
from notes import BassGuitar, Note, Rest, RockKit, Song, Track, hit
from notes.ears import TimbreProbe, rank_instruments, timbre_onset
from notes.engine import render_score


def test_dc_offset_does_not_move_the_detected_attack():
    sr = 24000
    note = np.sin(2*np.pi*330*np.arange(sr)/sr)
    stereo = np.pad(np.stack([note, -note]), ((0, 0), (2400, 0)))
    shifted = stereo + np.array([[.15], [-.23]])
    assert timbre_onset(shifted, sr) == 0
    assert timbre_onset(shifted, sr, remove_dc=True) == timbre_onset(stereo, sr) == 2400
    with pytest.raises(ValueError, match="silent"):
        timbre_onset(np.full(sr, .123), sr, remove_dc=True)
    with pytest.raises(ValueError, match="boolean"):
        timbre_onset(stereo, sr, remove_dc=1)
    candidate = {"bass": BassGuitar()}
    case = TimbreProbe(Note(40, .65), stereo, sr, .5, remove_dc=True)
    a, b = [rank_instruments(candidate, {"note": replace(case, audio=x)}) for x in (stereo, shifted)]
    assert a.means["bass"].loss == pytest.approx(b.means["bass"].loss)


def example(source, note):
    track = Track("probe", source, gain=-24.0)
    music = track(Rest(0.1) + note)
    score = Song(music, bpm=60, sample_rate=24000, seed=42, loudness=None).compile()
    audio = np.pad(render_score(score).audio, ((0, 0), (0, 12000)))
    return TimbreProbe(note, audio, 24000, 0.48)


@pytest.mark.parametrize(
    "base,chosen,note",
    [
        (BassGuitar(), BassGuitar.studio(), Note(40, 0.6, 0.75)),
        (RockKit(), RockKit.acoustic(), hit("snare", 0.25, 0.78)),
    ],
)
def test_known_instrument_with_opposite_polarity_stereo(base, chosen, note):
    case = example(chosen, note)
    x = case.audio.copy()
    x[1] *= -1.0
    probes = {"one": case, "two": replace(case, audio=np.pad(0.22 * x, ((0, 0), (480, 0))))}
    result = rank_instruments({"base": base, "exact": chosen}, probes)
    assert result.best == "exact"
    assert result.without_each() == {"one": "exact", "two": "exact"}
    assert result.means["exact"].loss < 1.0e-6
    assert result.means["base"].loss > 0.01
    assert set(result.cases) == set(probes)
    assert result.means["base"].loss == pytest.approx(np.mean([row["base"].loss for row in result.cases.values()]))
    assert rank_instruments({"first": chosen, "second": chosen}, {"one": case}).best == "first"


def test_omitting_a_probe_can_change_the_winner():
    a, b = BassGuitar(), BassGuitar.studio()
    note = Note(38, .6)
    result = rank_instruments({"a": a, "b": b}, {"first": example(a, note), "second": example(b, note)})
    assert result.without_each() == {"first": "b", "second": "a"}
    assert rank_instruments({"one": a}, {"x": example(b, note)}).without_each() == {}


def test_invalid_probes():
    case = example(BassGuitar(), Note(40, 0.6))
    for changes in (
        dict(rate=0),
        dict(audio=np.zeros(20000)),
        dict(audio=np.full(20000, np.nan)),
        dict(audio=np.ones((5, 24000))),
        dict(audio=np.ones(24000, dtype=np.int16)),
        dict(span=0.05),
        dict(span=4.0),
        dict(note=case.note + case.note),
    ):
        with pytest.raises(ValueError):
            rank_instruments({"bass": BassGuitar()}, {"invalid": replace(case, **changes)})
    with pytest.raises(ValueError):
        rank_instruments({}, {"test": case})
    with pytest.raises(ValueError):
        rank_instruments({"bass": BassGuitar()}, {})
