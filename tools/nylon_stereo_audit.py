"""Stereo microphone check on Meta Nylon Guitar calibration and held pitches.

The source-matched path uses the original mid signal only for comparison.
The instrument path independently synthesizes each string from score labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from nylon_audit import CTX, attack, cases, db, synth

from notes import ClassicalGuitar, ClassicalPair


def geometry(x):
    a, b = x
    left, right = np.mean(x * x, axis=1)
    return dict(
        balance=float(db(left) - db(right)),
        correlation=float(np.corrcoef(a, b)[0, 1]),
        width=float(db(np.mean((a - b) ** 2)) - db(np.mean((a + b) ** 2))),
    )


def difference(target, x):
    return {k: abs(target[k] - val) for k, val in geometry(x).items()}


def fixed(mid, level, lag):
    side = np.zeros_like(mid)
    side[lag:] = mid[:-lag] * level
    return np.stack((mid + side, mid - side))


def calibrate(folder):
    signals = []
    for _, x in cases(folder, "fit"):
        onset = attack(x)
        ref = x[:, onset : onset + 19200]
        signals.append((geometry(ref), ref.mean(0)))
    # Fit side level once. Select the latency in samples that minimizes
    # channel imbalance on calibration notes at the same sample rate.
    level = 10.0 ** (np.median([q["width"] for q, _ in signals]) / 20.0)

    def loss(lag):
        return np.mean([difference(ref, fixed(mid, level, lag))["balance"] for ref, mid in signals])

    _, lag = min((loss(lag), lag) for lag in (12, 24, 48, 72, 96, 120, 168, 240, 336))
    return dict(level=float(level), lag=lag)


def validate(folder, split, seed):
    control = calibrate(folder)
    pair = ClassicalPair()
    inst = ClassicalGuitar(width=0.0)
    rows = []
    for row, x in cases(folder, split):
        onset = attack(x)
        ref = x[:, onset : onset + 19200]
        target = geometry(ref)
        new = synth(inst, row, seed, technique="finger" if row["layer"] == 1 else "pick")
        start = attack(new)
        for tag, mid in [("original", ref.mean(0)), ("synth", new[0, start : start + 19200])]:
            modeled = pair.process(mid, CTX)
            np.testing.assert_allclose(modeled.sum(0) / np.sqrt(2.0), mid, atol=2e-14)
            row[tag] = dict(fixed=difference(target, fixed(mid, **control)), profile=difference(target, modeled))
        row["ref"] = target
        rows.append(row)
    result = {}
    for source in ("original", "synth"):
        result[source] = {}
        for tag in ("fixed", "profile"):
            result[source][tag] = {k: float(np.mean([r[source][tag][k] for r in rows])) for k in rows[0]["ref"]}
    print(split, control, result, flush=True)
    (folder / f"pair-{split}.json").write_text(
        json.dumps(dict(control=control, rows=rows, stats=result), allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=["dev", "test"])
    p.add_argument("--seed", type=int, default=403)
    args = p.parse_args()
    validate(args.folder, args.split, args.seed)
