"""Render a self-contained score into aligned 24-bit WAV tracks and a master."""
import argparse
import re
from pathlib import Path

import numpy as np
from notes import Score
from notes.engine import render_score, write_wav


def export(score, folder, workers):
    result = render_score(score, workers=workers, keep_stems=True)
    total = np.zeros_like(result.audio)
    for name, wave in result.stems.items():
        if not np.isfinite(wave).all() or np.max(abs(wave)) > 1:
            raise ValueError(f"{name} cannot be encoded without clipping, reduce the master loudness")
        total += wave
    np.testing.assert_allclose(total, result.audio, atol=1e-12, rtol=0.)
    folder.mkdir(exist_ok=True, parents=True)
    result.write(folder / "master.wav", bits=24)
    for i, (name, wave) in enumerate(result.stems.items(), 1):
        label = re.sub(r"[^\w-]+", "-", name).strip("-") or "track"
        write_wav(folder / f"{i:02}-{label}.wav", wave, result.sample_rate, bits=24)
    print(f"{len(result.stems)} tracks, max summation error {np.max(abs(total-result.audio)):.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    export(Score.from_json(args.score.read_text(encoding="utf-8")), args.output, args.workers)
