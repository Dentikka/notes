"""Calibrate on one player's stopped positions. Test another player.

Good-sounds packs 22 and 45 (CC BY 4.0, https://zenodo.org/records/4588740).
Only stable single notes, excluding pitches matching open strings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from cello_contact_audit import cello_theory, describe_cello
from notes import Cello
from notes.engine import RenderContext, Voice
from notes.engine.cello_contact import BODY_HZ, ORDER, STOPPED
from scipy.io import wavfile
from scipy.signal import resample_poly

KNOTS = np.array(BODY_HZ)
ORDER_AXIS = np.array(ORDER)


def take(d, info, r):
    p = d / "further" / r["name"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == info["members"][r["name"]]["sha256"]
    sr, x = wavfile.read(p)
    assert sr == 48000 and x.dtype.kind == "i" and x.ndim == 1
    x = x.astype(float) / 2 ** (x.itemsize * 8 - 1)
    n = len(x) // 480
    e = (x[: n * 480].reshape(n, 480) ** 2).mean(-1)
    active = np.flatnonzero(e > e.max() * 0.0063)
    center = np.clip(round((active[0] + active[-1] + 1) * 240), 24000, len(x) - 24000)
    return resample_poly(x[center - 24000 : center + 24000], 1, 2)


def basis(keys):
    h = np.broadcast_to(np.arange(1.0, 81.0), (len(keys), 80))
    hz = 440.0 * np.exp2((np.array(keys)[:, None] - 69) / 12.0) * h

    def interp(f, knots):
        location = np.interp(np.log2(f), np.log2(knots), np.arange(len(knots)))
        return np.maximum(0.0, 1.0 - abs(location[..., None] - np.arange(len(knots))))

    return np.concatenate([interp(hz, KNOTS), interp(h, ORDER_AXIS)], axis=-1), hz


def fit_body(features, keys, weight):
    n = len(features)
    base = cello_theory(np.array(keys), np.full(n, 0.65))
    x, hz = basis(keys)
    target = features[:, 23:] - base
    # Compare harmonic pressure relative to the low modes of the same note.
    x -= x[:, :4].mean(1, keepdims=True)
    target -= target[:, :4].mean(1, keepdims=True)
    valid = (hz < 7500.0) & (np.arange(1, 81) <= 46)
    w = valid * np.minimum(1.0, 4.0 / np.arange(1, 81)) * np.clip((features[:, 23:] + 92) / 30, 0.15, 1.0)
    reg = np.r_[np.full(len(KNOTS), weight), np.full(len(ORDER), weight)]
    a = x.reshape(-1, len(reg))
    score = target.ravel()
    t = np.zeros(len(reg))
    for _ in range(10):
        aw = a.T * (w.ravel() / np.hypot(1.0, (a @ t - score) / 5.0))
        t = np.linalg.solve(aw @ a + np.diag(reg), aw @ score)
    return t


def run(folder, checkpoint):
    info = json.loads((folder / "further-checked.json").read_text())
    rows = [r for r in info["rows"] if r["pitch"] not in (36, 43, 50, 57)]
    calibration = [r for r in rows if r["player"] == "margarita"]
    test = [r for r in rows if r["player"] == "nico"]
    if (len(calibration), len(test)) != (28, 59):
        raise ValueError("incomplete player split")
    keys = np.array([r["pitch"] for r in calibration])
    f = np.array([describe_cello(take(folder, info, r), r["pitch"]) for r in calibration])
    pars = fit_body(f, keys, 2.0)
    np.testing.assert_allclose(pars, STOPPED, rtol=0.0, atol=0.00051)
    ear = None
    if checkpoint:
        import torch
        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(checkpoint, device="cpu")
    output = []
    ctx = RenderContext(24000, 60.0)
    cache = {}
    for r in test:
        pitch = r["pitch"]
        y = take(folder, info, r)
        ref = describe_cello(y, pitch)
        if ear:
            emb = ear.embed_audio(y, 24000)
        if pitch not in cache:
            cache[pitch] = {}
            v = Voice(440.0 * 2 ** ((pitch - 69) / 12), pitch, 1.35, 0.65, {})
            for label, model in [
                ("old", Cello(vibrato=0.0)),
                ("open", Cello.open_strings()),
                ("stopped", Cello.stopped()),
            ]:
                w = model.voice(v, ctx, np.random.default_rng(42))[7200:31200]
                cache[pitch][label] = (describe_cello(w, pitch), ear.embed_audio(w, 24000) if ear else None)
        item = dict(id=r["id"], pitch=pitch)
        for label, (q, vec) in cache[pitch].items():
            item[label] = [
                float(abs(q[2] - ref[2])),
                float(abs(q[3] - ref[3])),
                float(np.mean(abs(q[3:23] - ref[3:23]))),
            ]
            if ear:
                item[label].append(float(emb @ vec))
        output.append(item)
    for label in ("old", "open", "stopped"):
        print(label, np.mean([r[label] for r in output], axis=0).round(4))
    report = dict(
        count=len(output), fields=["upper_db", "fundamental_db", "partial_db"] + (["mert"] if ear else []), rows=output
    )
    (folder / ("body-test-mert.json" if ear else "body-test.json")).write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    run(args.folder, args.checkpoint)
