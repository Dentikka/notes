"""Audit on held pitches shared across all strings and dynamics of TU-Note.

SingleSounds, DPA, https://doi.org/10.14279/depositonce-6747
Only derived measurements leave this tool. No source frames or phases
are loaded into the renderer. All comparison presets use the same calibration split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 24000
DYN = ("pp", "mp", "mf", "ff")
TOUCH = (0.35, 0.50, 0.65, 0.90)
TEST = {57, 60, 63, 66, 69, 72, 75, 78, 81, 84, 89, 93, 97, 102}
DEV = {58, 65, 71, 77, 82, 88, 98}
BANDS = (160, 400, 800, 1400, 2200, 3300, 4700, 6600, 9200)


def cases(folder, group, *, edges=False):
    info = json.loads((folder / "verified.json").read_text(encoding="utf-8"))
    digest = {Path(key).name: item["sha256"] for key, item in info["files"].items()}

    def checked(name):
        p = folder / "references" / name
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest[name]:
            raise ValueError(f"{name} corrupted")
        return p

    table = checked("list_Single.txt").read_text(encoding="utf-8-sig")
    for line in table.splitlines()[1:]:
        if not line.strip():
            continue
        name, wire, pos, key, _, dyn, _ = line.split()
        midi = int(key)
        if ("test" if midi in TEST else "dev" if midi in DEV else "fit") != group:
            continue
        if midi != 55 + 7 * "GDAE".index(wire) + int(pos):
            raise ValueError("inconsistent position")
        sr, a = wavfile.read(checked(name + ".wav"))
        assert sr == 96000 and a.dtype == np.int16 and a.ndim == 1
        bounds = checked(name + ".txt").read_text().split()
        assert bounds[1::2] == ["A", "C", "D", "B"]
        center, stop = map(float, bounds[2:5:2])
        start = round((center + 0.38) * sr)
        assert start / sr + 1.32 < stop
        ref = resample_poly(a[start : start + sr * 5 // 4].astype(float) / 32768, 1, 4)
        item = dict(id=name, key=midi, string=wire, dyn=dyn, pos=int(pos))
        if edges:
            item["contour"] = contour(a.astype(float) / 32768, sr, stop)
        yield item, ref


def contour(x, sr, stop):
    """dB relative to each local plateau. Silence beyond a short release is capped."""
    ms = sr // 1000
    j = round(stop * 1000)
    buf = np.pad(x, (0, max(0, (j + 400) * ms - len(x))))
    z = buf[: (j + 400) * ms].reshape(-1, ms)
    e = db(np.convolve((z * z).mean(axis=-1), np.ones(20) / 20, "same"))
    rise = e[:1500] - np.median(e[700:1450])
    start = np.flatnonzero(rise >= -20)[0]
    attack = rise[start + np.array([10, 30, 55, 85, 130, 200, 300, 460])]
    tail = e[j + np.array([0, 20, 50, 100, 150, 220, 350])] - np.median(e[j - 850 : j - 300])
    return dict(attack=attack.tolist(), release=np.maximum(tail, -50.0).tolist())


def db(power):
    return 10 * np.log10(np.maximum(1.0e-14, power))


def measure(x, hz):
    """Estimate partial energy in successive short frames, independently tracking pitch."""
    n = 1920
    hop = 1200
    seg = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    spectrum = abs(np.fft.rfft(seg * np.hanning(n), 8192)) ** 2
    freq = np.fft.rfftfreq(8192, 1 / SR)
    candidates = hz * np.exp2(np.arange(-110, 111, 1.0) / 1200)
    h = np.arange(1, min(10, int(9000 / candidates[-1])) + 1)
    bins = np.rint(candidates[:, None] * h / freq[1]).astype(int)
    f0 = candidates[np.argmax((spectrum[:, bins] ** 0.45).sum(axis=-1), axis=1)]
    order = np.arange(1, 1 + int(9000 / np.median(f0)))
    width = np.clip(0.15 * f0[:, None], 29.0, 80.0)
    center = f0[:, None] * order
    cdf = np.c_[np.zeros(len(spectrum)), np.cumsum(spectrum, axis=1)]
    idx = np.arange(len(spectrum))[:, None]
    harm = cdf[idx, np.searchsorted(freq, center + width)] - cdf[idx, np.searchsorted(freq, center - width)]
    power = spectrum.sum(axis=1)
    structure = db(harm / power[:, None])
    gap = abs(freq - np.maximum(1, np.rint(freq / f0[:, None])) * f0[:, None]) > 1.50 * width
    residual = []
    for a, b in zip(BANDS[:-1], BANDS[1:], strict=True):
        keep = gap & (freq >= a) & (freq < b)
        energy = (spectrum * keep).sum(1) * (b - a) / (freq[1] * np.maximum(1, keep.sum(1)))
        residual.append(float(np.median(db(energy / power))))
    edges = np.searchsorted(freq, np.geomspace(160.0, 9200.0, 26))
    bands = db(np.diff(cdf[:, edges], axis=1) / power[:, None])
    return dict(
        hz=float(np.median(f0)),
        spread=float(np.std(1200 * np.log2(f0 / hz))),
        harmonics=np.median(structure, axis=0).tolist(),
        noise=residual,
        bands=np.median(bands, axis=0).tolist(),
        motion=(np.percentile(structure, 80, axis=0) - np.percentile(structure, 20, axis=0)).tolist(),
        level=float(db(np.mean(x * x))),
        crest=float(np.median(db((seg**2).max(1) / (seg**2).mean(1)))),
    )


def extract(folder, group):
    rows = []
    for item, x in cases(folder, group):
        hz = 440.0 * np.exp2((item["key"] - 69) / 12.0)
        rows.append(dict(**item, ref=measure(x, hz)))
    return rows


def calibrate(folder):
    """Earlier bow_response method, now with separate tables for every string.

    Choose the attack and release independently by training MAE for each
    dynamic. Neither control reads any validation or test performance.
    """
    from notes import Violin
    from notes.engine.dsp import adsr

    tables = {}
    edges = {d: [] for d in DYN}
    for item, x in cases(folder, "fit", edges=True):
        vel = TOUCH[DYN.index(item["dyn"])]
        edges[item["dyn"]].append(item["contour"])
        measured = measure(x, 440.0 * 2 ** ((item["key"] - 69) / 12))
        order = np.arange(1.0, 81.0)
        f = order * measured["hz"]
        a = 0.35 + sum(
            g / (1 + ((f - f0) / w) ** 2) for f0, w, g in [(460, 100, 0.9), (550, 90, 0.7), (2400, 700, 1.8)]
        )
        p = (a * np.exp(-(order - 1) / (8 + 30 * 0.55 * vel)) / order) ** 2
        delta = np.zeros(20)
        n = min(20, len(measured["harmonics"]))
        delta[:n] = np.array(measured["harmonics"][:n]) - db(p[:n] / p.sum())
        values = 0.75 * np.clip(delta, -18.0, 18.0)
        tables.setdefault(item["string"], []).append((item["key"], vel, *values.tolist()))
    # Synthetic constant carrier, same velocity-independent legacy ADSR.
    grid = np.arange(0.04, 0.801, 0.02)
    time = np.arange(4 * SR) / SR
    curves = [
        contour(adsr(3 * SR, 4 * SR, SR, a, 0.3, 0.88, a) * np.sin(2 * np.pi * 440 * time), SR, 3.0) for a in grid
    ]
    best = {}
    for dyn, obs in edges.items():
        best[dyn] = {}
        for field in ("attack", "release"):
            target = np.array([v[field] for v in obs])
            errors = [np.abs(target - v[field]).mean() for v in curves]
            best[dyn][field] = float(grid[np.argmin(errors)])
    print("ADSR", best, flush=True)
    return {
        (wire, dyn): Violin(
            vibrato=0.0,
            bow_noise=0.014,
            bow_noise_highpass=160.0,
            bow_noise_lowpass=4200.0,
            bow_response=rows,
            **best[dyn],
        )
        for wire, rows in tables.items()
        for dyn in DYN
    }


def synth(item, mode, seed, sr, tuned, calibrated):
    from notes import Violin
    from notes.engine.base import RenderContext, Voice

    params = dict(violin_string=item["string"]) if mode in ("fingered", "bright") else {}
    model = Violin if mode == "old" else Violin.concert
    v = calibrated[item["string"], item["dyn"]] if mode == "calibrated" else model(vibrato=0.0)
    if mode == "bright":
        v = Violin.concert(vibrato=0.0, violin_color=1.0)
    midi = item["key"]
    hz = item["ref"]["hz"] if tuned else 440.0 * np.exp2((midi - 69) / 12.0)
    voice = Voice(hz, midi, 2.4, TOUCH[DYN.index(item["dyn"])], params)
    y = v.voice(voice, RenderContext(sr, 60.0), np.random.default_rng(seed))
    z = resample_poly(y, SR, sr)
    return z[round(0.76 * SR) : round(2.01 * SR)], contour(z, SR, voice.dur)


def transfer_cases(folder):
    """Good-sounds, pack 19, Neumann, https://zenodo.org/records/4588740.

    Use the middle 1.25 seconds of each active note. These recordings
    do not have the same attack and release annotations as TU-Note.
    """
    records = json.loads((folder / "transfer.json").read_text(encoding="utf-8"))
    for row in records["rows"]:
        file = folder / "transfer" / Path(row["name"]).name
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"{file} corrupted")
        sr, z = wavfile.read(file)
        assert z.ndim == 1 and z.dtype.kind == "i"
        x = resample_poly(z.astype(float) / 2 ** (z.dtype.itemsize * 8 - 1), SR, sr)
        step = SR // 100
        power = np.mean(x[: (len(x) // step) * step].reshape(-1, step) ** 2, axis=1)
        g = np.where(power >= np.percentile(power, 90) * 0.025)[0]
        n = 5 * SR // 4
        start = ((g[0] + g[-1]) * step - n) // 2
        assert start >= 0 and start + n <= len(x)
        yield row, x[start : start + n]


def compare(rows, name):
    def mae(a, b):
        return float(np.mean(abs(np.array(a) - np.array(b))))

    lookup = {}
    stats = []
    contrast = []
    for row in rows:
        a, b = row["ref"], row[name]
        h = min(len(a["harmonics"]), len(b["harmonics"]))
        first = min(h, 6)
        delta = np.array(a["harmonics"][:h]) - b["harmonics"][:h]
        target = np.array(a["harmonics"][:h])
        stats.append(
            dict(
                partials=float(np.mean(abs(delta[target > -52]))),
                first=float(np.mean(abs(delta[:first]))),
                noise=mae(a["noise"], b["noise"]),
                bands=mae(np.maximum(-55.0, a["bands"]), np.maximum(-55.0, b["bands"])),
                motion=mae(a["motion"][:first], b["motion"][:first]),
                spread=abs(a["spread"] - b["spread"]),
                crest=abs(a["crest"] - b["crest"]),
                level=a["level"] - b["level"],
                **({"mert": b["mert"]} if "mert" in b else {}),
            )
        )
        if "contour" not in row:
            continue
        for field in ("attack", "release"):
            stats[-1][field] = mae(row["contour"][field], b["contour"][field])
        key = (row["key"], row["dyn"])
        for other in lookup.get(key, []):
            n = min(h, len(other), 10)
            contrast.append(float(np.mean(abs(delta[:n] - other[:n]))))
        lookup.setdefault(key, []).append(delta)
    offset = np.median([v["level"] for v in stats])
    for s in stats:
        s["level"] = abs(s["level"] - offset)
    final = {k: round(float(np.mean([x[k] for x in stats])), 4) for k in stats[0]}
    if contrast:
        final.update(contrast=round(float(np.mean(contrast)), 4), pairs=len(contrast))
    return final, stats


def evaluate(folder, group, seed, sr, tuned, ear=None):
    rows = []
    calibrated = calibrate(folder)
    transfer = group == "transfer"
    tags = ("old", "calibrated", "fingered") if transfer else ("old", "calibrated", "auto", "fingered")
    material = transfer_cases(folder) if transfer else cases(folder, group, edges=True)
    for item, x in material:
        hz = 440.0 * np.exp2((item["key"] - 69) / 12.0)
        item["ref"] = measure(x, hz)
        if ear:
            ref = ear.embed_audio(x, SR)
        for tag in tags:
            y, edges = synth(item, tag, seed, sr, tuned, calibrated)
            item[tag] = measure(y, hz)
            item[tag]["contour"] = edges
            if ear:
                item[tag]["mert"] = float(ear.embed_audio(y, SR) @ ref)
        rows.append(item)
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    stats = {}
    for tag in tags:
        stats[tag], _ = compare(rows, tag)
        print(tag, stats[tag], flush=True)
    return dict(rows=rows, stats=stats, sr=sr, seed=seed, tuned=tuned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("group", choices=["fit", "dev", "test", "transfer"])
    parser.add_argument("--seed", type=int, default=403)
    parser.add_argument("--sr", type=int, default=44100)
    parser.add_argument("--tuned", action="store_true")
    parser.add_argument("--ear", type=Path)
    args = parser.parse_args()
    ear = None
    if args.ear:
        import torch
        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(args.ear, device="cpu")
    data = evaluate(args.folder, args.group, args.seed, args.sr, args.tuned, ear)
    mode = "tuned" if args.tuned else "score"
    extra = "-mert" if ear else ""
    path = args.folder / f"{args.group}-{mode}-{args.seed}{extra}.json"
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
