"""Evaluate acoustic string radiation on isolated, held-out Meta notes.

Numbers in the JSON are relative dB errors. Pressure is absolute dBFS.
Only windows present in a reference are scored. A missing synthesized
mode incurs a fixed floor. Multiple strings at one pitch stay together
when estimating uncertainty.
"""

import argparse
import hashlib
import io
import json
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import steel_audit as sa
from notes import SteelGuitar
from notes.engine import RenderContext, Voice
from notes.engine.coil import OPEN
from notes.engine.steel import STIFFNESS, TOUCH
from scipy.io import wavfile

sr = sa.SR


def db(x):
    return 20 * np.log10(np.maximum(abs(x), 1.0e-9))


def norm(x):
    return np.sqrt(np.mean(x * x, axis=-1))


def power(y):
    return db(np.sqrt(np.maximum(0.0, y)))


def hz(k):
    return 440.0 * np.exp2((np.asarray(k) - 69) / 12.0)


def onset(x):
    rms = norm(x[: sr // 2].reshape(-1, 48))
    return np.argmax(rms > 0.35 * rms.max()) * 48


times = np.array([0.055, 0.130, 0.25, 0.415, 0.635, 0.86, 1.14, 1.48, 1.85, 2.25, 2.7])
orders = np.arange(1.0, 25.0)


def describe(x, key, string):
    t0 = onset(x)
    a = x[t0:]
    z = np.full((len(times), len(orders), 3), np.nan)
    f0 = hz(key)
    b = STIFFNESS[string - 1] * 2 ** ((key - OPEN[string - 1]) / 6.0)
    f = orders * f0 * np.sqrt((1 + b * orders**2) / (1 + b))
    count = round(sr * 0.055)
    idx = np.round(times[:, None] * sr).astype(int) + np.arange(-count, count)
    ok = idx[:, -1] < len(a)
    y = a[idx[ok]] * np.hanning(2 * count)
    p = abs(np.fft.rfft(y, 16384)) * 2.0 / count
    center = np.rint(f * 16384 / sr).astype(int)
    width = min(40, round(f0 * 0.29 * 16384 / sr))
    k = np.clip(center[:, None] + np.arange(-width, width + 1), 1, p.shape[1] - 2)
    cand = p[:, k]
    peak = np.argmax(cand, 2)
    i = np.arange(len(p))[:, None]
    bins = k[np.arange(len(k))[None, :], peak]
    prev, at, after = (db(p[i, bins + j]) for j in (-1, 0, 1))
    dx = np.clip(0.5 * (prev - after) / np.minimum(-1.0e-7, prev + after - 2.0 * at), -0.5, 0.5)
    z[ok] = np.stack([db(np.max(cand, 2)), (bins + dx) * sr / 16384.0, at - db(np.quantile(cand, 0.12, axis=2))], 2)
    spec = p * p
    edges = np.rint(np.array(sa.EDGES) * 16384 / sr).astype(int)
    total = np.zeros((len(times), 12)) + np.nan
    total[ok] = np.add.reduceat(spec, edges, axis=1)[:, :12]
    return z, total, t0


def error(ref, model):
    a, p, _ = ref
    b, q, _ = model
    level = power(p.sum(1))
    other = power(q.sum(1))
    available = np.isfinite(level)
    if not available[1]:
        raise ValueError("insufficient reference after onset")

    def mean(x):
        values = x[np.isfinite(x)]
        return float(np.mean(values)) if values.size else None

    diff = (level - level[1]) - (other - other[1])
    foreground = np.where(np.isfinite(a[:, :, 0]), a[:, :, 0], -180.0)
    mask = (foreground > np.maximum(-85.0, foreground.max(1, keepdims=True) - 35.0)) & (a[:, :, 2] > 5.0)
    pressure = np.where(mask, abs(foreground - np.maximum(np.nan_to_num(b[:, :, 0], nan=-96.0), -96.0)), np.nan)
    shape = abs(np.maximum(-52.0, power(p) - level[:, None]) - np.maximum(-52.0, power(q) - other[:, None]))
    return dict(
        pressure=mean(pressure[:8, :6]),
        upper=mean(pressure[:8, 6:]),
        spectrum=mean(shape[:8]),
        decay=mean(abs(diff[2:8])),
        tail=mean(abs(diff[8:])),
        late_spectrum=mean(shape[8:]),
        time_ms=mean(np.array([abs(ref[2] - model[2]) * 1000 / sr])),
        envelope=[float(v) if np.isfinite(v) else None for v in diff],
    )


def render(voice, model, seed):
    return model.voice(voice, RenderContext(sr, 100.0), np.random.default_rng(seed))


def evaluate(job):
    path, r, seed = job
    key, wire, layer = r["pitch"], r["string"], r["layer"]
    if (
        wire not in range(1, 7)
        or key - OPEN[wire - 1] != r["fret"]
        or layer not in (1, 2, 3)
        or (key in sa.TEST) != (r["split"] == "test")
    ):
        raise ValueError("invalid steel note or pitch split")
    with zipfile.ZipFile(path) as z, warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, x = wavfile.read(io.BytesIO(z.read(r["member"])))
    if rate != sr or x.ndim != 2 or x.shape[1] != 2 or x.dtype != np.int32:
        raise ValueError("expected 48 kHz stereo PCM")
    reference = describe(x[: 4 * sr].mean(1) / 2**31, key, wire)
    v = Voice(hz(key), key, 2.92, TOUCH[layer - 1], dict(string=wire))
    out = dict(r)
    for name in ("responsive", "concert"):
        y = render(v, getattr(SteelGuitar, name)(), seed + 100 * key + 10 * wire + layer)
        out[name] = error(reference, describe(y, key, wire))
    return out


def summarize(rows):
    result = {}
    for metric in ("pressure", "upper", "spectrum", "decay", "tail", "late_spectrum"):
        use = [r for r in rows if r["responsive"][metric] is not None and r["concert"][metric] is not None]
        if not use:
            continue
        pitches = np.array([q["pitch"] for q in use])
        a = np.array([[r[k][metric] for k in ("responsive", "concert")] for r in use])
        diffs = a[:, 0] - a[:, 1]
        cnt = np.array([[diffs[pitches == key].sum(), sum(pitches == key)] for key in np.unique(pitches)])
        totals = cnt[np.random.default_rng(907).integers(len(cnt), size=(5000, len(cnt)))].sum(1)
        result[metric] = dict(
            n=len(a),
            mean=a.mean(0).tolist(),
            wins=int((diffs > 0).sum()),
            interval=np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5]).tolist(),
        )
    return result


def audit(folder, split, seed, workers):
    path = folder / "steel-v1.0.1.zip"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sa.DIGEST:
            raise ValueError("check the Meta archive")
    rows = [r for r in json.loads((folder / "steel-index.json").read_text()) if r["split"] == split]
    expected = 150 if split == "test" else 225
    if (
        len(rows) != expected
        or len({r["member"] for r in rows}) != expected
        or len({(r["string"], r["pitch"], r["layer"]) for r in rows}) != expected
    ):
        raise ValueError("incomplete or duplicated note selection")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(evaluate, [(path, r, seed) for r in rows], chunksize=3))
    return dict(seed=seed, split=split, summary=summarize(out), rows=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--seed", type=int, default=1281)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    result = audit(args.folder, args.split, args.seed, args.workers)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result["summary"]))
