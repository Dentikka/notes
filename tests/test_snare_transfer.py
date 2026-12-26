import hashlib
import runpy
from pathlib import Path

import numpy as np
import pytest

audit = runpy.run_path(str(Path(__file__).parents[1]/'examples/snare_transfer.py'))


def test_snare_measurement_ignores_leading_silence_and_gain_but_keeps_decay():
    class Ear:
        def embed_audio(self, y, sr):
            return y

    sr = audit['SR']
    t = np.arange(sr)/sr
    wave = np.cos(2*np.pi*220*t)*np.exp(-t/.08)
    features = audit['features']
    start, _, levels, aligned = features(np.pad(.03*wave, (127, 0)), Ear())
    assert start == 127
    _, _, reference, audio = features(wave, Ear())
    np.testing.assert_allclose(levels, reference, atol=1e-7)
    np.testing.assert_allclose(aligned, audio, atol=1e-12)
    _, _, shorter, _ = features(wave*np.exp(-t/.08), Ear())
    assert shorter[0, -1] < levels[0, -1]-10


def test_incomplete_hit_is_rejected_after_onset():
    with pytest.raises(ValueError, match='shorter'):
        audit['align'](np.r_[np.zeros(12000), np.ones(12000)])


def test_duplicate_decoded_hits_get_one_vote(tmp_path, monkeypatch):
    unique = audit['unique_hits']
    wave = np.random.default_rng(42).normal(size=18000)
    samples = [wave, np.pad(wave, (100, 0)), wave[::-1]]
    cases = []
    for i in range(3):
        path = tmp_path/str(i)
        path.write_bytes(bytes([i]))
        cases.append(dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    monkeypatch.setitem(unique.__globals__, 'load', lambda path, sr: samples[int(path.name)][None])
    assert [case for case, _ in unique(cases)] == [cases[0], cases[2]]
