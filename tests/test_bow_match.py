from dataclasses import replace

import numpy as np
import pytest
from notes import Cello, Note, Song, Track, Violin, cat
from notes.ears import TimbreProbe, fit_bow_voice, fit_violin_air
from notes.ears.bow_match import _select
from notes.engine import build_instrument, render_score


def test_common_air_mode_ignores_gain_and_absent_peaks():
    sr = 24000
    t = np.arange(sr)/sr
    rows = []
    for k in (76, 80, 84, 87):
        x = np.sin(2*np.pi*440*2**((k-69)/12)*t)
        for velocity, level in [(.35, .1), (.9, .04)]:
            rows.append((k, velocity, x+level*np.sin(2*np.pi*284*t)))
    hz, q, soft, loud = fit_violin_air(rows, sr)
    assert hz == pytest.approx(284.) and 4 <= q <= 35.
    np.testing.assert_allclose([soft, loud], [-20., -27.96], atol=.05)
    assert fit_violin_air(rows, sr, previews=[a for _, _, a in rows]) == ()
    with pytest.raises(ValueError):
        fit_violin_air(rows, sr, previews=[x])
    assert fit_violin_air(rows[:4]+[(k, v, np.sin(2*np.pi*880*t)) for k, v, _ in rows[4:]], sr) == ()
    with pytest.raises(ValueError):
        fit_violin_air(rows[:6], sr)
    with pytest.raises(ValueError):
        fit_violin_air([(57, .5, x)], sr)


def test_reject_one_lucky_pitch_and_keep_baseline_on_ties():
    costs = np.array([[10., 0., 8.], [1., 1.1, .9], [1., 1.1, .9], [1., 1.1, 1.]])
    assert _select(costs) == 2
    assert _select(costs[:, :2]) == 0
    assert _select(np.ones((5, 3))) == 0


@pytest.mark.parametrize('base,goal', [
    (Violin.chamber(), Violin.chamber(violin_color=1., pressure_rise=1.)),
    (Cello.arco(cello_string='auto', relative_strings=True), Cello.arco(cello_string='auto', bow_build=1.)),
])
def test_match_sustained_notes_and_preserve_unrelated_controls(base, goal):
    cases = []
    for key in [60, 63, 66, 69]:
        note = Note(key, .64, .62)
        score = Song(Track("probe", goal, gain=-28.)(note), bpm=60, seed=42,
                     sample_rate=24000, loudness=None).compile()
        x = render_score(score, workers=1).audio
        cases.append(TimbreProbe(note, x, 24000))
    with pytest.raises(ValueError, match='distinct'):
        fit_bow_voice(base, cases[:3]+cases[:1])
    match = fit_bow_voice(base, cases+cases[:1])
    assert match.pitches == (60, 63, 66, 69)
    assert match.improved == 4 and match.fitted_db < 1.e-6
    assert match.instrument == goal == build_instrument(match.instrument.to_spec())
    with pytest.raises(ValueError, match="one note"):
        fit_bow_voice(base, [replace(cases[0], note=cat(note, note))])
    with pytest.raises(ValueError, match="sustained"):
        fit_bow_voice(base, [replace(cases[0], note=Note(60, .12))])
    with pytest.raises(ValueError):
        fit_bow_voice(Violin(), cases)
