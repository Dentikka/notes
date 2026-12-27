"""Calibrate and score held cello notes at different bowing points and speeds.

Good-sounds, CC BY 4.0, https://zenodo.org/records/4588740
Only the 222 individual cello open-string strokes in pack 4, Neumann.
The first recording of each condition is calibration. Remaining takes
of the same condition are evaluation. All analysis is on mono signals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes import Cello
from notes.engine import RenderContext, Voice
from notes.engine.cello_contact import COEFFICIENTS
from scipy.io import wavfile
from scipy.signal import resample_poly


def power_db(p):
    return 10 * np.log10(np.maximum(1e-20, p))


def cello_audio(d, r):
    sr, x = wavfile.read(d / "cello" / r["name"])
    assert sr == 48000 and x.ndim == 1 and x.dtype.kind == "i"
    x = x.astype(float) / 2 ** (x.itemsize * 8 - 1)
    block = sr // 100
    e = power_db((x[: len(x) // block * block].reshape(-1, block) ** 2).mean(-1))
    ix = np.flatnonzero(e > e.max() - 22.0)
    center = round((ix[0] + ix[-1] + 1) * block / 2)
    assert center >= sr // 2 and center + sr // 2 <= len(x)
    return resample_poly(x[center - sr // 2 : center + sr // 2], 1, 2)


def describe_cello(x, pitch):
    f = np.fft.rfftfreq(65536, 1 / 24000)
    p = abs(np.fft.rfft(x * np.hanning(len(x)), 65536)) ** 2
    f0 = 442.0 * 2 ** ((pitch - 69) / 12)
    candidates = f0 * 2 ** (np.arange(-65, 66) / 1200.0)
    h = np.arange(1, 81)
    # Estimate pitch with the energy of several partials. The fundamental
    # can be weaker than the third partial, especially on the lowest string.
    bins = np.rint(candidates[:, None] * h[:10] / f[1]).astype(int)
    score = np.sum(np.sqrt(p[bins]), axis=1)
    freq = candidates[np.argmax(score)]
    j0 = np.searchsorted(f, freq * (h - 0.25))
    j1 = np.searchsorted(f, freq * (h + 0.25))
    harm = np.array([p[left:right].sum() for left, right in zip(j0, j1, strict=True)])
    db = np.maximum(-55.0, power_db(harm[:20] / harm[:20].sum()))
    upper = power_db(p[(f >= 2500.0) & (f < 6000.0)].sum() / p[(f >= 50.0) & (f < 9000.0)].sum())
    return np.r_[
        freq, power_db(np.mean(x * x)), upper, db, power_db(2.0 * harm / (65536 * np.sum(np.hanning(len(x)) ** 2)))
    ]


def cello_theory(keys, velocities):
    h = np.arange(1.0, 81.0)
    f = 440.0 * np.exp2((keys[:, None] - 69) / 12.0) * h
    body = 0.35 + sum(
        g / (1.0 + ((f - f0 / 2.2) / (w / 2.2)) ** 2)
        for f0, w, g in ((460, 100, 0.9), (550, 90, 0.7), (2400, 700, 1.8))
    )
    return 20.0 * np.log10(
        0.88
        * 0.32
        / np.sqrt(2.0)
        * velocities[:, None] ** 1.5
        * body
        * np.exp(-(h - 1.0) / (8 + 30 * 0.55 * velocities[:, None]))
        / h
    )


HARMONICS = np.r_[np.arange(1.0, 21.0), 23.0, 31.0, 42.0, 55.0, 70.0]


def fit_open(labels, measurements):
    """Effective log-pressure correction, open-string intercepts and shared slopes."""
    strings, dyn, position, speed = labels.T
    keys = np.array([69, 57, 50, 43, 36])[strings]
    f = 440.0 * np.exp2((keys[:, None] - 69) / 12.0) * np.arange(1.0, 81.0)
    model = cello_theory(keys, 0.50 + 0.15 * dyn)
    actual = measurements[:, 23:]
    cols = np.column_stack([np.eye(4)[strings - 1], dyn - 1, position - 1, speed - 1])
    fits = []
    for start, end in [*((j, j) for j in range(1, 21)), (21, 26), (27, 35), (36, 48), (49, 60), (61, 80)]:

        def band(z, start=start, end=end):
            return power_db((10.0 ** (z[:, start - 1 : end] / 10.0)).sum(-1))

        usable = f[:, end - 1] < 11200.0
        y = (band(actual) - band(model))[usable]
        x = cols[usable]
        w = np.ones(len(x))
        for _ in range(10):
            a = x.T * w
            coef = np.linalg.solve(a @ x + np.diag([0.25] * 4 + [6.0] * 3), a @ y)
            w = 1.0 / np.hypot(1.0, (x @ coef - y) / 4.0)
        fits.append(coef)
    return np.array(fits).T


def info(rows):
    return np.array(
        [
            [
                r["string"],
                ["p", "mf", "f"].index(r["dynamic"]),
                ["tasto", "middle", "ponticello"].index(r["position"]),
                ["slow", "medium", "fast"].index(r["speed"]),
            ]
            for r in rows
        ]
    )


def synth(params, model):
    string, dyn, pos, speed = params
    pitch = (57, 50, 43, 36)[string - 1]
    if model == "old":
        source = Cello(vibrato=0.0)
    elif model == "noise":
        source = Cello(vibrato=0.0, bow_noise=0.006, bow_noise_lowpass=3200.0)
    elif model == "neutral":
        source = Cello.open_strings()
    else:
        source = Cello.open_strings(bow_position=pos - 1, bow_speed=speed - 1)
    v = Voice(440.0 * 2 ** ((pitch - 69) / 12), pitch, 1.35, (0.50, 0.65, 0.80)[dyn], {})
    return source.voice(v, RenderContext(24000, 60), np.random.default_rng(42))[7200:31200]


def run(folder, checkpoint=None):
    meta = json.loads((folder / "cello-checked.json").read_text())
    rows = meta["rows"]
    for row in rows:
        path = folder / "cello" / row["name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["members"][row["name"]]["sha256"]:
            raise ValueError(f"wrong cello recording {path.name}")
    labels = info(rows)
    train = np.array([r["split"] == "fit" for r in rows])
    if len(rows) != 222 or sum(train) != 108 or len(set(map(tuple, labels[train]))) != 108:
        raise ValueError("incomplete calibration grid")
    recordings = [cello_audio(folder, r) for r in rows]
    ref = np.array([describe_cello(x, r["pitch"]) for x, r in zip(recordings, rows, strict=True)])
    estimated = fit_open(labels[train], ref[train])
    np.testing.assert_allclose(estimated, COEFFICIENTS, rtol=0.0, atol=0.00051)
    ear = None
    if checkpoint:
        import torch
        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(checkpoint, device="cpu")
        targets = np.array([ear.embed_audio(x, 24000) for x, t in zip(recordings, train, strict=True) if not t])
    summary = {}
    scores = {}
    for mode in ("old", "noise", "neutral", "contact"):
        waves = {}
        features = []
        cache = {}
        for r, v in zip(rows, labels, strict=True):
            tag = tuple(v if mode == "contact" else v[:2])
            if tag not in cache:
                wave = synth(v, mode)
                cache[tag] = describe_cello(wave, r["pitch"])
                if ear:
                    waves[tag] = ear.embed_audio(wave, 24000)
            features.append(cache[tag])
        difference = np.array(features) - ref
        trim = float(np.median(-difference[train, 1]))
        held = difference[~train]
        z = np.column_stack([abs(held[:, 1] + trim), abs(held[:, 2]), abs(held[:, 3]), abs(held[:, 3:23]).mean(1)])
        if ear:
            predicted = np.array([waves[tuple(v if mode == "contact" else v[:2])] for v in labels[~train]])
            z = np.column_stack([z, (predicted * targets).sum(-1)])
        summary[mode] = dict(
            trim=trim,
            mean=z.mean(0).tolist(),
            by_string=[z[labels[~train, 0] == i].mean(0).tolist() for i in [1, 2, 3, 4]],
        )
        scores[mode] = z.tolist()
        print(mode, np.round(z.mean(0), 3), flush=True)
    result = dict(
        fields=["rms_db", "upper_db", "fundamental_db", "partial_db"] + (["mert"] if ear else []),
        sr=24000,
        seed=42,
        summary=summary,
        labels=labels[~train].tolist(),
        scores=scores,
    )
    (folder / ("cello-mert.json" if ear else "cello-results.json")).write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    run(args.folder, args.checkpoint)
