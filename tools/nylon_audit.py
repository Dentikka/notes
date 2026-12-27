"""Audit classical guitar technique, loudness and decay by held MIDI pitch.

Meta Nylon Guitar v1.0.1 (CC0), separate non-overlapping pitch splits.
https://github.com/facebookincubator/Meta-open-sound/releases/tag/meta-nylon-guitar-v1.0.1
FreePats Spanish classical guitar (CC0) supplies an external mono check.
https://freepats.zenvoid.org/Guitar/acoustic-guitar.html
No reference audio or recorded phase data is exported.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import subprocess
import warnings
import zipfile
from itertools import product
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from notes import ClassicalGuitar, NylonGuitar, SteelGuitar
from notes.ears import nylon_touch
from notes.engine import RenderContext, Voice
from notes.engine.coil import OPEN

SR = 48000
CTX = RenderContext(SR, 90.0)
DIGEST = "3bf96ab82c6577077135210fe1c8696dbb98a562bff2dafe0fe9cf8ba56ca0dc"
TEST = {41, 44, 47, 51, 54, 57, 60, 63, 66, 69, 72, 75, 78, 81}
DEV = {43, 49, 56, 62, 68, 74, 80}
WIRE = ("HighE", "B", "G", "D", "A", "LowE")
NAMES = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")
TOUCH = (0.6, 0.6, 0.9)
TIMES = ((0, 25), (25, 100), (110, 220), (240, 440), (455, 690), (730, 970), (990, 1120))
EDGES = np.array([65, 115, 155, 210, 270, 330, 435, 580, 770, 1050, 1450, 2000, 2700, 3800, 5400, 7600, 10800])


def cases(folder, split):
    path = folder / "nylon-v1.0.1.zip"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("archive checksum")
    seen = set()
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".wav"):
                continue
            m = re.fullmatch(
                r"INSGuitarNylon_String(HighE|LowE|A|B|D|G)_Vel(01Finger|02Pick|03Pick)_([A-G]s?)([2-5])_01",
                Path(name).stem,
            )
            if not m:
                raise ValueError(name)
            wire = WIRE.index(m[1]) + 1
            pitch = 12 * (int(m[4]) + 1) + NAMES.index(m[3])
            layer = int(m[2][:2])
            seen.add((wire, pitch, layer))
            if ("test" if pitch in TEST else "dev" if pitch in DEV else "fit") != split:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", wavfile.WavFileWarning)
                sr, x = wavfile.read(io.BytesIO(z.read(name)))
            assert sr == SR and x.shape[1] == 2 and x.dtype == np.int32
            yield (
                dict(wire=wire, pitch=pitch, layer=layer, fret=pitch - OPEN[wire - 1]),
                x[: 2 * SR].T.astype(float) / 2**31,
            )
    assert len(seen) == 348


def external(folder):
    import imageio_ffmpeg

    root = folder / "SpanishClassicalGuitar-SFZ+FLAC-20190618"
    path = root / "SpanishClassicalGuitar-20190618.sfz"
    sfz = path.read_text(encoding="utf-8")
    for area in sfz.split("<region>")[1:]:
        pitch = int(re.search(r"\b(?:key|pitch_keycenter)=(\d+)", area)[1])
        if not 40 <= pitch <= 83:
            continue
        rel = re.search(r"sample=(samples/[A-G]#?\d\.flac)", area)[1]
        args = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-i",
            str(root / rel),
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ]
        x = np.frombuffer(subprocess.check_output(args), dtype="<f4").astype(float)
        wire = next(j for j, k in enumerate(OPEN, 1) if pitch >= k)
        yield dict(wire=wire, pitch=pitch, layer=1, fret=pitch - OPEN[wire - 1]), x[None, :]


def db(x):
    return 10.0 * np.log10(np.maximum(1.0e-14, x))


def attack(x):
    y = x.mean(0)[:4800]
    return int(np.argmax((y.reshape(-1, 48) ** 2).mean(1) > 0.008 * (y.reshape(-1, 48) ** 2).mean(1).max())) * 48


def features(y, pitch, times=TIMES):
    at = attack(y)
    x = y.mean(axis=0)[at:]
    if len(x) < times[-1][1] * 48:
        raise ValueError("note too short")
    out = []
    env = []
    for a, b in times:
        clip = x[a * 48 : b * 48]
        n = max(4096, 1 << (len(clip) - 1).bit_length())
        f = np.fft.rfftfreq(n, 1.0 / SR)
        p = abs(np.fft.rfft(clip * np.hanning(len(clip)), n)) ** 2
        bins = np.searchsorted(f, EDGES)
        bands = np.diff(np.r_[0, np.cumsum(p)][bins])
        out.append(np.maximum(-50.0, db(bands / max(1e-14, bands.sum()))))
        env.append(db(np.mean(clip**2)))
    first = x[:4800]
    p = abs(np.fft.rfft(first * np.hanning(len(first)), 9600)) ** 2
    hi = db(np.sum(p[500:]) / np.sum(p))
    part = x[4800:19200]
    power = abs(np.fft.rfft(part * np.hanning(len(part)), 48000)) ** 2
    freq = 440.0 * np.exp2((pitch - 69) / 12.0)
    # Find the common pitch from up to four harmonics, then measure each one.
    candidates = freq * np.exp2(np.arange(-68, 69) / 1200.0)
    bins = np.rint(candidates[:, None] * np.arange(1, 5)).astype(int)
    f0 = candidates[np.argmax(np.sum(power[bins] ** 0.42, axis=1))]
    band = np.rint(f0 * np.arange(1, 9)).astype(int)
    delta = np.minimum(0.33 * f0, np.maximum(11.0, 0.025 * band))
    h = np.array([power[int(k - u) : int(k + u) + 1].sum() for k, u in zip(band, delta, strict=True)])
    harm = np.maximum(-50.0, db(h / max(1.0e-14, power.sum())))
    rms = db(np.mean(first**2))
    return dict(
        shape=np.array(out).tolist(),
        level=float(rms),
        decay=(np.array(env[2:]) - rms).tolist(),
        upper=float(hi),
        harmonics=harm.tolist(),
        onset=int(at // 48),
        pitch=float(f0),
        crest=float(db(np.max(first**2)) - rms),
        first10=float(db(np.mean(first[:480] ** 2)) - rms),
    )


def synth(src, row, seed, *, technique=None):
    k = row["pitch"]
    params = dict(string=row["wire"])
    if technique:
        params["technique"] = technique
    v = Voice(440.0 * np.exp2((k - 69) / 12.0), k, 1.4, TOUCH[row["layer"] - 1], params)
    rng = np.random.default_rng(seed + 100 * k + row["wire"])
    y = src.voice(v, CTX, rng)[None, :]
    for fx in src.inserts():
        y = fx.process(y, CTX)
    return y


def tune(folder):
    # A light, middle and high stopped position on every string.
    rows = [(q, features(x, q["pitch"])) for q, x in cases(folder, "fit") if q["fret"] in (0, 1, 7, 8, 13, 14, 18, 19)]
    best = {"steel": {}}
    for layer in (1, 2, 3):
        part = [(q, r) for q, r in rows if q["layer"] == layer]
        scores = []
        for brightness, treble, excitation in product((0.15, 0.55, 0.95), (0.7, 2.4), ("displacement", "velocity")):
            params = dict(brightness=brightness, treble_decay=treble, excitation=excitation)
            src = NylonGuitar(**params)
            error = []
            for q, ref in part:
                b = features(synth(src, q, 74), q["pitch"])
                error.append(float(np.abs(np.array(ref["shape"]) - b["shape"]).mean()))
            scores.append((np.mean(error), params))
        win, params = min(scores, key=lambda a: a[0])
        print(layer, len(part), win, params, flush=True)
        best[str(layer)] = params
        # A stronger timbre control gives SteelGuitar separate pluck
        # hardness at the same note velocity for each playing technique.
        scores = []
        for value in (0.0, 0.25, 0.5, 0.75, 1.0):
            src = SteelGuitar(attack="prepared", pick_hardness=value)
            error = []
            for q, ref in part:
                b = features(synth(src, q, 74), q["pitch"])
                error.append(np.abs(np.array(ref["shape"]) - b["shape"]).mean() + 0.25 * abs(ref["upper"] - b["upper"]))
            scores.append((np.mean(error), value))
        best["steel"][str(layer)] = min(scores)[1]
        print("steel", layer, best["steel"][str(layer)], flush=True)
    (folder / "baseline.json").write_text(json.dumps(best, indent=2))


def score(rows, tag, trim=None):
    def mae(a, b):
        return float(np.mean(abs(np.array(a) - b)))

    if trim is None:
        trim = float(np.median([r["ref"]["level"] - r[tag]["level"] for r in rows]))
    values = []
    for r in rows:
        a, b = r["ref"], r[tag]
        v = {k: mae(a[k], b[k]) for k in ("shape", "harmonics", "decay", "upper", "crest", "first10")}
        v.update(
            level=abs(a["level"] - b["level"] - trim),
            attack=mae(a["shape"][0], b["shape"][0]),
            held=mae(a["shape"][2:], b["shape"][2:]),
        )
        if "mert" in b:
            v["mert"] = b["mert"]
        values.append(v)
    stats = {k: round(float(np.mean([v[k] for v in values])), 4) for k in values[0]}
    stats.update(trim=trim, n=len(rows))
    return stats, values


def technique(rows, tag):
    groups = {}
    for a in rows:
        groups.setdefault((a["pitch"], a["wire"]), {})[a["layer"]] = a
    output = []
    for (pitch, wire), by in groups.items():
        first, medium, strong = by[1], by[2], by[3]

        def contrast(name, a, b):
            return b[name]["upper"] - a[name]["upper"]

        finger = contrast(tag, first, medium)
        hard = contrast(tag, medium, strong)
        output.append(
            dict(
                pitch=pitch,
                wire=wire,
                step=finger,
                firm=hard,
                error=abs(contrast("ref", first, medium) - finger),
                firm_error=abs(contrast("ref", medium, strong) - hard),
                ordered=int(finger > 0 and hard > 0),
            )
        )
    return output


def evaluate(folder, group, seed, ear):
    params = json.loads((folder / "baseline.json").read_text())
    tuned = {i: NylonGuitar(**params[str(i)]) for i in range(1, 4)}
    old = NylonGuitar()
    steel = SteelGuitar(attack="prepared")
    profiled = {i: SteelGuitar(attack="prepared", pick_hardness=params["steel"][str(i)]) for i in range(1, 4)}
    guitar = ClassicalGuitar(width=0.0)
    rows = []
    # Two FreePats tails end before one second. Use the same shorter
    # analysis for all external notes and all candidate instruments.
    times = (*TIMES[:5], (730, 900)) if group == "outside" else TIMES
    samples = int(0.9 * SR) if group == "outside" else SR
    for row, x in external(folder) if group == "outside" else cases(folder, group):
        voices = {
            "nylon": (old, None),
            "adjusted": (tuned[row["layer"]], None),
            "steel": (steel, None),
            "profiled": (profiled[row["layer"]], None),
            "concert": (guitar, "finger" if row["layer"] == 1 else "pick"),
        }
        if group == "outside":
            voices["pick"] = (guitar, "pick")
        else:
            for name, options in (("audio", {}), ("position", dict(string=row["wire"], pitch=row["pitch"]))):
                touch = nylon_touch(x, SR, **options)
                guess = 1 if touch.technique == "finger" else (2 if touch.velocity == 0.6 else 3)
                row[name] = dict(layer=guess, margin=touch.margin)
            voices["estimated"] = (guitar, touch.technique)
        row["ref"] = features(x, row["pitch"], times)
        if ear:
            a = attack(x)
            ref = ear.embed_audio(x.mean(0)[a : a + samples], SR)
        for tag, (source, gesture) in voices.items():
            choice = row
            if tag == "estimated":
                choice = dict(row, layer=row["position"]["layer"])
                if choice["layer"] == row["layer"]:
                    row[tag] = row["concert"]
                    continue
            y = synth(source, choice, seed, technique=gesture)
            row[tag] = features(y, row["pitch"], times)
            if ear:
                a = attack(y)
                row[tag]["mert"] = float(ear.embed_audio(y.mean(0)[a : a + samples], SR) @ ref)
        rows.append(row)
        if len(rows) % 30 == 0:
            print(group, len(rows), flush=True)
    stats = {}
    calibration = None if group in ("fit", "outside") else json.loads((folder / "fit-stats.json").read_text())
    for tag in voices:
        trim = None if calibration is None else calibration[tag]["trim"]
        stats[tag], _ = score(rows, tag, trim)
        print(tag, stats[tag], flush=True)
    if group != "outside":
        for tag in ["ref", *voices]:
            items = technique(rows, tag)
            print(
                tag,
                "ordered",
                sum(r["ordered"] for r in items),
                "/",
                len(items),
                "median contrast",
                round(float(np.median([r["step"] for r in items])), 2),
                flush=True,
            )
    if group == "fit":
        (folder / "fit-stats.json").write_text(json.dumps(stats, indent=2))
    suffix = "-mert" if ear else ""
    (folder / f"{group}-{seed}{suffix}.json").write_text(json.dumps(dict(rows=rows, stats=stats), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("group", choices=["tune", "fit", "dev", "test", "outside"])
    parser.add_argument("--seed", type=int, default=403)
    parser.add_argument("--ear", type=Path)
    args = parser.parse_args()
    if args.group == "tune":
        tune(args.folder)
        return
    ear = None
    if args.ear:
        import torch

        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(args.ear, device="cpu")
    evaluate(args.folder, args.group, args.seed, ear)


if __name__ == "__main__":
    main()
