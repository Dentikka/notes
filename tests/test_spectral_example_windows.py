import hashlib
import runpy
import warnings
from pathlib import Path

import numpy as np


def test_short_reference_skips_late_window_without_empty_rms_or_model_loading(tmp_path, monkeypatch):
    examples = Path(__file__).parents[1]/'examples'
    monkeypatch.syspath_prepend(str(examples))
    function = runpy.run_path(str(examples/'spectral_embeddings.py'))['compare']
    calls = []

    class Ear:
        def embed_audio(self, audio, sr):
            calls.append(len(audio))
            assert len(audio) >= sr*.1
            return np.array([1., 0.])

    path = tmp_path/'reference.wav'
    path.write_bytes(b'controlled test input')
    sr = 44100
    audio = .1*np.sin(2*np.pi*220*np.arange(round(.9*sr))/sr)
    monkeypatch.setitem(function.__globals__, 'MertEar', lambda checkpoint: Ear())
    monkeypatch.setitem(function.__globals__, 'load', lambda *args, **kwargs: np.stack([audio, audio]))
    case = {'id': 'short', 'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        result = function([case], tmp_path, tmp_path, tmp_path/'out', tmp_path/'unused-model')
    assert result[0]['windows']['late'] is None
    assert result[0]['windows']['early'] == {'first': 1., 'second': 1.}
    assert len(calls) == 3
