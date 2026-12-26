import copy
import runpy
from pathlib import Path

import numpy as np
import pytest
from notes import Note, Song, Track
from notes.engine import build_instrument, render_score
from notes.ir import Score


def proposal_function(monkeypatch):
    examples = Path(__file__).parents[1]/'examples'
    monkeypatch.syspath_prepend(str(examples))
    return runpy.run_path(str(examples/'spectral_decay_audit.py'))['propose']


def inputs():
    case = {'id': 'known', 'baselines': {'source': {'type': 'bass_guitar', 'pickup_position': .17}}}
    ref = [{'reliable': True, 'decay_db_per_second': x} for x in [4., 1., 100., 2., 4.]]
    source = [{'reliable': True, 'decay_db_per_second': 8.} for _ in range(5)]
    ref[3]['reliable'] = False
    row = {'id': 'known', 'windows': {'early': {
        'reference': {'frequency_support': 1., 'partials': ref},
        'source': {'frequency_support': 1., 'partials': source}}}}
    return [case], [row]


def test_decay_initializer_bounds_and_reliability_keep_original_inputs(monkeypatch):
    cases, rows = inputs()
    before = copy.deepcopy(cases)
    propose = proposal_function(monkeypatch)
    result = propose(cases, rows, 'source')
    spec = result[0]['baselines']['modal_proposal']
    assert spec['pickup_position'] == .17
    assert spec['partial_t60_scales'] == [2., 8., .25, 1., 2.]
    assert cases == before
    rows[0]['windows']['early']['source']['frequency_support'] = .9
    assert propose(cases, rows, 'source')[0]['baselines']['modal_proposal']['partial_t60_scales'] == [1.]*5


def test_decay_initializer_refuses_changed_losses_and_misaligned_rows(monkeypatch):
    cases, rows = inputs()
    propose = proposal_function(monkeypatch)
    cases[0]['baselines']['source']['partial_t60_scales'] = [2.]
    with pytest.raises(ValueError, match='unchanged modal losses'):
        propose(cases, rows, 'source')
    rows[0]['id'] = 'different'
    with pytest.raises(ValueError, match='identical order'):
        propose(cases, rows, 'source')


def test_decay_proposal_renders_through_normal_score_json(monkeypatch):
    cases, rows = inputs()
    proposal = proposal_function(monkeypatch)(cases, rows, 'source')
    changed = build_instrument(proposal[0]['baselines']['modal_proposal'])
    before = build_instrument(cases[0]['baselines']['source'])

    def score(instrument):
        return Song(Track('bass', instrument)(Note(33, dur=.8, vel=.7)),
                    bpm=60, sample_rate=8000, seed=911).compile()

    ir = score(changed)
    audio = render_score(ir).audio
    assert np.isfinite(audio).all()
    assert not np.array_equal(audio, render_score(score(before)).audio)
    assert np.array_equal(audio, render_score(Score.from_json(ir.to_json())).audio)
