"""Audit isolated acoustic plucks without storing audio, phases or fitted tunings.

Pass the indexed Meta Steel Guitar folder from steel_audit.py, or a folder
with the fifteen original MartinGM2 WAVs and --martin. The latter uses one
assumed velocity and the highest playable open string. The primary models
use only nominal score parameters. Guided results are deliberately separate.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import steel_audit as sa
from notes import SteelGuitar
from notes.ears import pluck_motion
from notes.ears.steel_motion import _drift, track
from notes.engine import RenderContext, Voice
from notes.engine.coil import OPEN
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = sa.SR
CTX = RenderContext(SR, 100.0)


def samples(folder, martin):
    if martin:
        files = sorted(folder.glob("MartinGM2_*.wav"))
        if len(files) != 15:
            raise ValueError("Expected 15 individual MartinGM2 plucks")
        for p in files:
            sr, x = wavfile.read(p)
            if sr != 44100 or x.ndim != 1 or x.dtype != np.int16:
                raise ValueError(f"Check original mono 16-bit Martin sample {p}")
            key = int(p.name.split("_")[1])
            wire = next(i + 1 for i, m in enumerate(OPEN) if key >= m)
            yield (wire, key, 2), resample_poly(x.astype(float) / 32768.0, 160, 147)
        return
    path = folder / "steel-v1.0.1.zip"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sa.DIGEST:
            raise ValueError("Check the Meta archive")
    rows = json.loads((folder / "steel-index.json").read_text())
    seen = set()
    with zipfile.ZipFile(path) as z:
        for q in rows:
            if q["pitch"] not in sa.TEST:
                continue
            k = (q["string"], q["pitch"], q["layer"])
            if q["split"] != "test" or k in seen:
                raise ValueError("Check the split or duplicates")
            seen.add(k)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", wavfile.WavFileWarning)
                sr, x = wavfile.read(io.BytesIO(z.read(q["member"])))
            if sr != SR or x.ndim != 2 or x.dtype != np.int32:
                raise ValueError("Expected 48 kHz stereo WAV")
            yield k, x[: 2 * SR].mean(axis=1) / 2**31
    if len(seen) != 150:
        raise ValueError("Incomplete test split")


def observe(x, key):
    env = sa.rms(x[: SR // 2].reshape(-1, 48), 1)
    if not env.max():
        raise ValueError("silent attack")
    a = x[np.argmax(env > 0.35 * env.max()) * 48 :]
    peaks = track(a, SR, 440 * np.exp2((key - 69) / 12))
    powers = []
    for start, stop in sa.TIMES:
        segment = a[start * 48 : stop * 48]
        if len(segment) < (stop - start) * 48:
            powers.append(np.full(12, np.nan))
            continue
        win = np.hanning(len(segment))
        nfft = 16384
        y = np.abs(np.fft.rfft(segment * win, nfft)) ** 2 * 2.0 / (nfft * np.sum(win * win))
        powers.append(np.add.reduceat(y, np.rint(np.array(sa.EDGES) * nfft / SR).astype(int))[:-1])
    return dict(peaks=peaks, drift=_drift(peaks)[0], power=np.array(powers))


def waveform(model, row, seed, tension=None, *, attack_cents=None):
    wire, key, layer = row
    params = {"string": wire}
    if tension is not None:
        params["tension"] = tension
    if attack_cents is not None:
        params["attack_cents"] = attack_cents
    voice = Voice(440 * np.exp2((key - 69) / 12.0), key, 1.8, sa.V[layer - 1], params)
    return model.voice(voice, CTX, np.random.default_rng(seed + 100 * key + 10 * wire + layer))


def mean(x):
    return float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else None


def errors(a, b):
    # Missing model partials use a fixed floor. An absent reference
    # window, e.g. after the end of a short sample, is not scored.
    ref = a["peaks"]
    strongest = np.max(np.where(np.isfinite(ref[:, :, 1]), ref[:, :, 1], -200.0), axis=1, keepdims=True)
    mask = (ref[:, :, 1] > np.maximum(-87.0, strongest - 40.0)) & (ref[:, :, 2] > 6.0)
    x = ref[:, :, 1]
    y = np.maximum(-96.0, np.nan_to_num(b["peaks"][:, :, 1], nan=-96.0))
    pressure = np.where(mask, abs(x - y), np.nan)
    decay = np.where(mask & mask[1:2], abs((x - x[1:2]) - (y - y[1:2])), np.nan)
    cents = abs(a["drift"] - b["drift"])
    spectral = abs(sa.shape(a["power"]) - sa.shape(b["power"]))
    level = 10 * np.log10(a["power"].sum(-1) / b["power"].sum(-1))

    # Also compare relative to the sounding partial power in each frame,
    # cancelling differences in microphone level between instruments.
    def relative(db):
        total = np.sum(np.where(mask, 10.0 ** (0.1 * db), 0.0), axis=1, keepdims=True)
        return db - 10.0 * np.log10(np.maximum(1.0e-16, total))

    relative_db = np.where(mask, abs(relative(x) - relative(y)), np.nan)
    return dict(
        pitch=mean(cents[np.arange(len(cents)) != 5]),
        start_cents=mean(cents[:4]),
        late_cents=mean(cents[6:]),
        H1_6_db=mean(pressure[:, :6]),
        H1_12_db=mean(pressure),
        relative_db=mean(relative_db),
        H1_6_decay=mean(decay[2:, :6]),
        shape=mean(spectral),
        shape_late=mean(spectral[5:]),
        broad_decay=mean(abs(level[2:] - level[1])),
    )


def summarize(rows, controls):
    """Use matched rows. Keep all string and velocity observations together by pitch."""
    result = {}
    for metric in rows[0][controls[0]]:
        x = np.array([[r[k][metric] for k in controls] for r in rows], dtype=float)
        ok = np.all(np.isfinite(x), axis=1)
        if not ok.any():
            continue
        z = x[ok]
        change = z[:, 0] - z[:, -1]
        pitch = np.array([r["pitch"] for r in rows])[ok]
        notes, counts = np.unique(pitch, return_counts=True)
        delta = np.array([change[pitch == k].sum() for k in notes])
        idx = np.random.default_rng(625).integers(len(notes), size=(12000, len(notes)))
        ci = np.percentile(delta[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])
        order = np.argsort(-z[:, -1])
        good = [r for r, use in zip(rows, ok, strict=True) if use]
        worst = [
            dict(pitch=good[j]["pitch"], wire=good[j]["wire"], layer=good[j]["layer"], errors=z[j].tolist())
            for j in order[:4]
        ]
        result[metric] = dict(
            n=len(z),
            pitches=len(notes),
            mean=z.mean(0).tolist(),
            ci=ci.tolist(),
            wins=int((change > 0).sum()),
            largest=worst,
        )
    return result


def compare(pair, observed, seeds):
    wire, key, layer = pair
    ref = observe(observed, key)
    controls = {"base": SteelGuitar(attack="prepared"), "current": SteelGuitar.responsive()}
    gesture = pluck_motion(observed, SR, key)
    strength = gesture.tension_for(wire, sa.V[layer - 1])
    fast = gesture.attack_cents_for(wire, sa.V[layer - 1])
    row = dict(wire=wire, pitch=key, layer=layer, estimated_tension=strength, attack_cents=fast)
    for name in ("base", "current", "guided", "attack"):
        if (name == "guided" and strength is None) or (name == "attack" and fast is None):
            row[name] = row["current"]
            continue
        model = controls.get(name, controls["current"])
        take = strength if name == "guided" else None
        attack = fast if name == "attack" else None
        values = [errors(ref, observe(waveform(model, pair, seed, take, attack_cents=attack), key)) for seed in seeds]
        row[name] = {k: mean(np.array([v[k] for v in values], dtype=float)) for k in values[0]}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--martin", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[907, 1931, 3479])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        parser.error("expected distinct nonnegative seeds")
    if args.workers < 1:
        parser.error("workers must be positive")
    keys, signals = zip(*samples(args.folder, args.martin), strict=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(compare, keys, signals, repeat(args.seeds)):
            rows.append(result)
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    report = dict(
        seeds=args.seeds,
        standalone=summarize(rows, ["base", "current"]),
        assisted=summarize(rows, ["current", "guided"]),
        attack_fit=summarize(rows, ["current", "attack"]),
        rows=rows,
    )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(len(rows), report["standalone"]["pitch"]["mean"])


if __name__ == "__main__":
    main()
