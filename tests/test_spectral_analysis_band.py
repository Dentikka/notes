import runpy
from pathlib import Path

import numpy as np
import pytest


def test_analysis_highpass_preserves_tone_and_rejects_subsonic_drift():
    process = runpy.run_path(str(Path(__file__).parents[1]/'examples/spectral_capacity.py'))['analysis_band']
    sr = 8000
    time = np.arange(2*sr)/sr
    tone = .1*np.sin(2*np.pi*110*time)
    audio = tone+.2*np.sin(2*np.pi*5*time)
    assert process(audio, sr, None, 110.) is audio
    filtered = process(audio, sr, 20., 110.)
    core = slice(sr//2, 3*sr//2)
    assert np.sqrt(np.mean((filtered[core]-tone[core])**2)) < .001
    with pytest.raises(ValueError):
        process(audio, sr, 30., 110.)
