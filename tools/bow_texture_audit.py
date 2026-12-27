"""Audit one-second bowed-string textures with fixed score dynamics.

Use the TU-Note and Good-sounds folders from violin_audit.py and
cello_stopped_audit.py or a folder of verified Karoryfer held notes.
Each group is evaluated independently. The renderer never sees the
recording, its pitch contour or estimated level.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

import cello_contact_audit as ca
import cello_stopped_audit as cs
import numpy as np
import violin_audit as va
from notes import Cello, Violin
from notes.ears import measure_bow_texture
from notes.engine import RenderContext, Voice
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 24000
CTX = RenderContext(SR, 60.0)
EXPECTED = dict(violin=100, bright=37, cello=59, open=114, solo=136)


def outside(loc):

    data = json.loads((loc / "index.json").read_text())
    for q in data:
        if not q["name"].endswith(".wav"):
            continue
        p = loc / q["name"]
        if hashlib.sha256(p.read_bytes()).hexdigest() != q["sha256"]:
            raise ValueError(p)
        note, octave, dyn, direction = re.fullmatch(r"([A-G]b?)(\d)_(\w+)_(\w)\.wav", p.name).groups()
        key = 24 + 12 * int(octave) + ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B").index(note)
        rate, signal = wavfile.read(p)
        x = signal.astype(float) / 2 ** (signal.dtype.itemsize * 8 - 1)
        if rate != 44100 or len(x) < 2 * rate:
            raise ValueError("Check the original Karoryfer files")
        if x.ndim == 2:
            x = x.mean(1)
        env = np.mean(x[: len(x) // 441 * 441].reshape(-1, 441) ** 2, axis=1)
        active = np.flatnonzero(env >= env.max() * 0.0063)
        f = round((active[0] + active[-1] + 1) * 441 * 0.5)
        window = round(0.55 * rate)
        index = int(np.clip(f, window, len(x) - window))
        s = resample_poly(x[index - window : index + window], SR, rate)[:SR]

        yield (
            dict(
                key=key,
                id=p.name,
                tag="solo",
                vel={"p": 0.35, "mp": 0.50, "mf": 0.65, "f": 0.85}[dyn],
                direction=direction,
            ),
            s,
        )


def samples(root, tag, split):
    bow = vln = root
    if tag == "solo":
        yield from outside(root)
    if tag == "violin":
        for q, x in va.cases(vln, split):
            yield (
                dict(key=q["key"], id=q["id"], wire=q["string"], vel=va.TOUCH[va.DYN.index(q["dyn"])], tag=tag),
                x[3000:-3000],
            )
    if tag == "bright":
        for q, x in va.transfer_cases(vln):
            if (q["key"] % 2 == 0) != (split == "fit"):
                continue
            yield (
                dict(key=q["key"], id=q["id"], wire=q["string"], vel=va.TOUCH[va.DYN.index(q["dyn"])], tag=tag),
                x[3000:-3000],
            )
    if tag == "cello":
        info = json.loads((bow / "further-checked.json").read_text())
        for q in info["rows"]:
            if q["pitch"] in (36, 43, 50, 57) or (q["player"] == "margarita") != (split == "fit"):
                continue
            yield dict(key=q["pitch"], id=q["id"], wire=q["string"], vel=0.65, tag=tag), cs.take(bow, info, q)
    if tag == "open":
        info = json.loads((bow / "cello-checked.json").read_text())
        for q in info["rows"]:
            if (q["split"] == "fit") != (split == "fit"):
                continue
            if (
                hashlib.sha256((bow / "cello" / q["name"]).read_bytes()).hexdigest()
                != info["members"][q["name"]]["sha256"]
            ):
                raise ValueError("Check open string source")
            yield (
                dict(
                    key=q["pitch"],
                    id=q["id"],
                    wire=q["string"],
                    vel={"p": 0.5, "mf": 0.65, "f": 0.8}[q["dynamic"]],
                    tag=tag,
                    position=["tasto", "middle", "ponticello"].index(q["position"]) - 1,
                    speed=["slow", "medium", "fast"].index(q["speed"]) - 1,
                ),
                ca.cello_audio(bow, q),
            )


def base(q):
    if q["tag"] == "open":
        return Cello.open_strings(bow_position=q["position"], bow_speed=q["speed"])
    if q["tag"] in ("cello", "solo"):
        return Cello.stopped()
    return Violin.concert(vibrato=0.0, violin_color=float(q["tag"] == "bright"))


def stroke(q, seed, model=None):
    if model is None:
        model = base(q)
    key = q["key"]
    params = {"violin_string": q["wire"]} if q["tag"] in ("violin", "bright") else {}
    v = Voice(440.0 * np.exp2((key - 69) / 12.0), key, 1.56, q["vel"], params)
    x = model.voice(v, CTX, np.random.default_rng(seed))
    return x[SR * 2 // 5 : SR * 7 // 5]


def models(q):
    old = base(q)
    if q["tag"] in ("violin", "bright"):
        return dict(previous=old, full=replace(old, bow_texture=1.0))
    surface = replace(old, cello_model="chamber", bow_noise=0.025, bow_noise_lowpass=None)
    return dict(
        previous=old, motion=replace(old, bow_texture=1.0), surface=surface, full=replace(surface, bow_texture=1.0)
    )


def errors(ref, obs):
    """Report partial motion on supported reference lines; count lost lines."""

    def mae(a, b):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        return float(np.mean(abs(a[ok] - b[ok]))) if np.any(ok) else None

    a, b = np.asarray(ref.movement_db, dtype=float), np.asarray(obs.movement_db, dtype=float)
    wanted = np.isfinite(a)
    missing = wanted & ~np.isfinite(b)
    # A missing model line contributes zero movement, plus a reported miss.
    b = np.nan_to_num(b)
    return dict(
        pitch=abs(ref.pitch[0] - obs.pitch[0]),
        level=abs(ref.level[0] - obs.level[0]),
        high=abs(ref.brightness[0] - obs.brightness[0]),
        crest=abs(ref.crest_db - obs.crest_db),
        h6=mae(ref.partials_db[:6], obs.partials_db[:6]),
        spectrum=mae(np.maximum(-55.0, ref.spectrum_db), np.maximum(-55.0, obs.spectrum_db)),
        friction=mae(ref.friction_db, obs.friction_db),
        movement=mae(a, b),
        low=mae(a[:3], b[:3]),
        middle=mae(a[3:9], b[3:9]),
        upper=mae(a[9:], b[9:]),
        misses=int(missing.sum()),
        lines=int(wanted.sum()),
        pitch20=abs(ref.pitch[1] - obs.pitch[1]),
        level20=abs(ref.level[1] - obs.level[1]),
        high20=abs(ref.brightness[1] - obs.brightness[1]),
    )


def evaluate(i, pair, seeds):
    q, x = pair
    ref = measure_bow_texture(x, SR, q["key"])
    result = dict(q, offset=ref.offset_cents, truth=[ref.pitch[0], ref.level[0], ref.brightness[0], ref.crest_db])
    for name, model in models(q).items():
        measures = [measure_bow_texture(stroke(q, i + seed, model), SR, q["key"]) for seed in seeds]
        trials = [errors(ref, y) for y in measures]

        def avg(values):
            finite = [v for v in values if v is not None]
            return float(np.mean(finite)) if finite else None

        result[name] = {k: avg(r[k] for r in trials) for k in trials[0]}
        result[name]["observed"] = np.mean(
            [[z.pitch[0], z.level[0], z.brightness[0], z.crest_db] for z in measures], axis=0
        ).tolist()
    return result


def summarize(rows, labels):
    def group(field):
        values = np.array([[row[m][field] for m in labels] for row in rows], dtype=float)
        use = np.all(np.isfinite(values), axis=1)
        if not use.any():
            return None
        z = values[use]
        pitches = np.array([row["key"] for row in rows])[use]
        keys, n = np.unique(pitches, return_counts=True)
        delta = z[:, 0] - z[:, -1]
        grouped = np.array([delta[pitches == k].sum() for k in keys])
        ix = np.random.default_rng(4113).integers(len(keys), size=(12000, len(keys)))
        ci = np.percentile(grouped[ix].sum(1) / n[ix].sum(1), [2.5, 97.5])
        order = np.argsort(-z[:, -1])[:3]
        ids = [r["id"] for r, keep in zip(rows, use, strict=True) if keep]
        return dict(
            n=len(z),
            pitches=len(keys),
            means=z.mean(0).tolist(),
            ci=ci.tolist(),
            wins=int(sum(delta > 0.0)),
            worst=[dict(id=ids[j], errors=z[j].tolist()) for j in order],
        )

    return {f: group(f) for f in rows[0][labels[0]] if f != "observed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("group", choices=EXPECTED)
    parser.add_argument("--seeds", type=int, nargs="+", default=[611, 1747, 2711])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("expected positive workers and unique nonnegative seeds")
    work = list(samples(args.folder, args.group, "test"))
    if len(work) != EXPECTED[args.group] or len({q["id"] for q, x in work}) != len(work):
        raise ValueError(f"Check exercise manifest for {args.group}")
    labels = list(models(work[0][0]))
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(evaluate, range(len(work)), work, repeat(args.seeds)), 1):
            rows.append(row)
            if i % 20 == 0:
                print(i, len(work), flush=True)
    result = dict(group=args.group, seeds=args.seeds, labels=labels, summary=summarize(rows, labels), rows=rows)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for f in ("pitch", "level", "high", "middle", "friction", "h6", "spectrum"):
        r = result["summary"][f]
        if r is not None:
            print(f, r["n"], np.round(r["means"], 3), np.round(r["ci"], 3))


if __name__ == "__main__":
    main()
