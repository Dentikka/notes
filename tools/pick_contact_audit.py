"""Audit pick approach and release against synchronized EG-IPT DI and mic pairs.

Use one or more local test.json manifests with single/ WAV files beside them.
The 40% DI crossing anchors both channels. The prefix is part of the synth
signal, including for the reference model. No reference waveform enters it.
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
from notes import Cabinet, SingleCoilGuitar
from notes.engine import RenderContext, Voice
from notes.engine.coil import OPEN
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 48000
MS = SR // 1000


def read(directory, name, hashes):
    if Path(name).name != name or not name.endswith(".wav"):
        raise ValueError("Invalid sample name")
    path = directory / "single" / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
        raise ValueError(f"Checksum mismatch: {name}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, x = wavfile.read(path)
    if rate != 96000 or x.ndim != 1 or x.dtype != np.int32:
        raise ValueError("Expected 96 kHz mono PCM32")
    return resample_poly(x.astype(float) / 2**31, 1, 2)


def frames(x):
    return np.sqrt(np.mean(x[: len(x) // MS * MS].reshape(-1, MS) ** 2, axis=1))


def measure(di, mic):
    level = frames(di)
    peak = level.max()
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Invalid direct signal")
    crossings = {p: int(np.argmax(level >= peak * p / 100)) for p in (5, 7, 10, 40)}
    center = crossings[40]
    result = {f"rise_{p}_ms": center - crossings[p] for p in (5, 7, 10)}
    for name, x in (("di", di), ("mic", mic)):
        if center < 9 or (center + 130) * MS > len(x) or not np.isfinite(x).all():
            raise ValueError("Expected finite audio with 9 ms before and 130 ms after release")
        scale = np.sqrt(np.mean(x[(center + 60) * MS : (center + 130) * MS] ** 2))
        if not scale:
            raise ValueError("Silent sustain")
        db = 20 * np.log10(np.maximum(frames(x)[center - 9 : center + 20] / scale, 1e-8))
        result[name + "_before_db"] = db[:9].tolist()
        result[name + "_after_db"] = db[9:].tolist()
    return result


def perform(wire, fret, focus):
    ctx = RenderContext(SR, 100.0)
    guitar = SingleCoilGuitar.dual_pick(amplified=False, pick_softness=1.0, pick_focus=focus)
    key = OPEN[wire - 1] + fret
    v = Voice(440.0 * 2 ** ((key - 69) / 12), key, 1.0, 0.75, dict(string=wire))
    lead, body = guitar.voice_with_lead(v, ctx, np.random.default_rng(619 + wire * 100 + fret))
    di = guitar.inserts()[0].process(np.concatenate((lead, body[:SR]))[None], ctx)[0]
    mic = Cabinet(model="stack_mic", room=0.0).process(di[None], ctx)[0]
    return measure(di, mic)


def evaluate(manifests):
    rows = []
    seen = set()
    for path in manifests:
        data = json.loads(path.read_text(encoding="utf-8"))
        hashes = {r["path"]: r["sha"] for r in data}
        for r in data:
            name = r["path"]
            if not name.endswith("_DI.wav"):
                continue
            wire, fret = r["wire"], r["fret"]
            if not 1 <= wire <= 6 or not 0 <= fret <= 22 or (wire, fret) in seen:
                raise ValueError(f"Duplicate or invalid string/fret: {wire}/{fret}")
            seen.add((wire, fret))
            di = read(path.parent, name, hashes)
            mic = read(path.parent, name.replace("_DI.wav", "_dyn.wav"), hashes)
            rows.append(
                dict(
                    name=name, ref=measure(di, mic), original=perform(wire, fret, 0.0), focused=perform(wire, fret, 1.0)
                )
            )
    if not rows:
        raise ValueError("No direct signals")
    summary = {}
    for k in rows[0]["ref"]:
        ref = np.asarray([r["ref"][k] for r in rows])
        errors = []
        for model in ("original", "focused"):
            delta = np.asarray([r[model][k] for r in rows]) - ref
            errors.append(abs(delta).reshape(len(rows), -1).mean(1))
        a, b = errors
        summary[k] = dict(original=float(a.mean()), focused=float(b.mean()), wins=int(sum(b < a - 1.0e-6)))
    return dict(count=len(rows), mae=summary, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.manifests)
    print(report["count"], report["mae"])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
