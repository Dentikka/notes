"""Calibrate and compare procedural drums on isolated 16-channel MuldjordKit 3 strikes.

Lars Muldjord, CC BY 4.0. Drum samples provided by DrumGizmo.org.
https://www.drumgizmo.org/wiki/doku.php?id=kits:muldjordkit
FOLDER contains the six instrument XML files and references/NUMBER-NAME.wav.
Use the named close microphone. Estimate velocity from layer rank only.
All microphone signals for one stroke stay in the same split.
"""

from __future__ import annotations

import argparse
import json
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from notes import RockKit
from notes.engine import RenderContext, Voice
from notes.engine.instruments.rock_drums import _TOM
from notes.engine.shells import LEVEL, LOSS, PITCH
from notes.ir.gm import GM_DRUMS
from scipy.io import wavfile
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt

sr = 44100
ctx = RenderContext(sr, 120.0)
times = np.array([0.026, 0.055, 0.09, 0.13, 0.18, 0.26, 0.38, 0.56, 0.80, 1.1])
art = {"Tom1": "tom_hi", "Tom2": "tom_mid", "Tom3": "tom_lo", "Tom4": "tom_floor", "KdrumL": "kick", "KdrumR": "kick"}
counts = dict(Tom1=11, Tom2=13, Tom3=15, Tom4=20, KdrumL=25, KdrumR=26)
# A subset of these hits had been heard as stereo downmixes.
known = {"Tom2": set(range(5, 13)), "KdrumL": {1, 2, 19, 20, 25}}


def catalog(folder):
    for group, total in counts.items():
        samples = ET.parse(folder / (group + ".xml")).getroot().find("samples")
        if len(samples) != total:
            raise ValueError("Expected MuldjordKit 3")
        for n, hit in enumerate(samples, 1):
            name = f"{n}-{group}.wav"
            if hit.attrib["name"] != f"{group}-{n}" or not all(c.attrib["file"] == "samples/" + name for c in hit):
                raise ValueError(f"Unexpected mapping for {name}")
            channels = {c.attrib["channel"]: int(c.attrib["filechannel"]) - 1 for c in hit}
            if sorted(channels.values()) != list(range(16)):
                raise ValueError("Expected all 16 channels")
            if group == "KdrumR":
                role = "transfer"
            elif n % 2 == 1 or n == total:
                role = "fit"
            elif n in known.get(group, set()) or n % 6 == 0:
                role = "development"
            else:
                role = "test"
            yield dict(
                group=group,
                id=n,
                role=role,
                filename=name,
                channel=channels[group],
                velocity=0.2 + 0.8 * (n - 1) / (total - 1),
            )


def recording(folder, row):
    path = folder / "references" / row["filename"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, x = wavfile.read(path)
    if rate != sr or x.ndim != 2 or x.shape[1] != 16:
        raise ValueError(f"Expected sixteen channels at 44.1 kHz in {path.name}")
    y = x[:, row["channel"]]
    y = y.astype(float) / (2.0 ** (8 * x.dtype.itemsize - 1)) if x.dtype.kind == "i" else y.astype(float)
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError("invalid audio")
    return y[onset(y, sr) :]


def db(e):
    return 10 * np.log10(1.0e-16 + e)


def onset(x, sr):
    n = int(sr / 1000)
    p = np.mean(x[: n * 250].reshape(-1, n) ** 2, axis=1)
    return n * int(np.flatnonzero(p > 0.01 * p.max())[0])


def fft(x, sr, t, span):
    n = round(sr * span)
    a = max(0, round(sr * t - n / 2))
    y = x[a : a + n]
    w = np.hanning(len(y))
    return abs(np.fft.rfft(w * y, 2 * sr))[:24000] ** 2 * 4 / w.sum() ** 2


def low(x, sr, name):
    ranges = {
        "Tom1": (101, 188),
        "Tom2": (77, 146),
        "Tom3": (72, 128),
        "Tom4": (52, 100),
        "KdrumL": (24, 104),
        "KdrumR": (24, 104),
    }
    lo, hi = ranges[name]
    freqs = []
    levels = []
    for t in [0.026, 0.055, 0.09, 0.13, 0.18, 0.26, 0.38, 0.56, 0.8, 1.1]:
        p = fft(x, sr, t, 0.052 if t < 0.055 else 0.078 if t < 0.13 else 0.108 if t < 0.26 else 0.166)
        idx = p[lo * 2 : hi * 2].argmax() + lo * 2
        freqs.append(idx / 2)
        levels.append(db(p[idx]))
    return np.array([freqs, levels])


def synth(name, v, inst, seed):
    kind = art[name]
    y = inst.voice(Voice(0.0, GM_DRUMS[kind], 0.09, v, {"sound": kind}), ctx, np.random.default_rng(seed))
    return y


def features(signal, tom):
    samples = round(1.6 * sr)
    xx = sosfilt(butter(2, 23.0, fs=sr, btype="highpass", output="sos"), np.asarray(signal, float))
    power = np.cumsum(xx**2)
    if not len(power) or power[-1] <= 1e-14:
        raise ValueError("silent")
    q = np.searchsorted(power, np.array([0.50, 0.95, 0.99]) * power[-1]) * 1000 / sr
    y = np.zeros(samples)
    y[: min(len(y), len(xx))] = xx[: len(y)]
    base = float(np.mean(y[:4410] ** 2))
    peak = 1000.0 * np.argmax(abs(y)) / sr
    crest = db(np.max(y**2) / base)
    env = db(np.mean(y.reshape(-1, 441) ** 2, axis=1) / base)
    windows = [
        (0, 0.012),
        (0.012, 0.036),
        (0.036, 0.090),
        (0.090, 0.20),
        (0.20, 0.36),
        (0.36, 0.60),
        (0.60, 0.9),
        (0.9, 1.35),
    ]
    spectra = []
    for a, b in windows:
        frame = y[round(sr * a) : round(sr * b)]
        w = np.hanning(len(frame))
        p = abs(np.fft.rfft(w * frame, 32768)) ** 2
        f = np.fft.rfftfreq(32768, 1 / sr)
        idx = np.searchsorted(f, np.geomspace(25.0, 12500.0, 24))
        energy = np.add.reduceat(p, idx)[:-1] / max(p.sum(), 1.0e-20)
        spectra.append(np.maximum(-54.0, db(energy * np.mean(frame**2) / base)))
    spectrum = np.array(spectra)
    values = []
    if tom:
        for t in times[:7]:
            p = fft(y, sr, t, 0.052 if t < 0.055 else 0.078 if t < 0.13 else 0.108 if t < 0.26 else 0.166)
            k = p[80:450].argmax() + 80
            values.append(k / 2 if db(p[k] / base) > -43.0 else 0.0)
    ring = y[13230:22050]
    p = abs(np.fft.rfft(ring * np.hanning(len(ring)))) ** 2
    f = np.fft.rfftfreq(len(ring), 1 / sr)
    residual = db(p[(f >= 900.0) & (f < 1500.0)].sum() / max(1.0e-20, p.sum()) * np.mean(ring**2) / base)
    return dict(
        level=float(db(base)),
        env=np.maximum(-54.0, env),
        peak=float(peak),
        crest=float(crest),
        spectrum=spectrum,
        pitch=np.array(values),
        percent=q,
        high=max(-80.0, float(residual)),
        window=y,
    )


def compare(ref, y):
    err = abs(ref["spectrum"] - y["spectrum"])
    mask = np.maximum(ref["spectrum"], y["spectrum"]) > -50.0
    keep = np.maximum(ref["env"], y["env"]) > -50.0
    out = dict(
        spectrum=float(err[mask].mean()),
        attack=float(err[:2][mask[:2]].mean()),
        envelope=float(abs(ref["env"] - y["env"])[keep].mean()),
        peak_ms=abs(y["peak"] - ref["peak"]),
        crest=abs(y["crest"] - ref["crest"]),
        t95=abs(ref["percent"][1] - y["percent"][1]),
        level=y["level"] - ref["level"],
        upper=abs(ref["high"] - y["high"]),
    )
    if len(ref["pitch"]):
        out["pitch"] = float(abs(ref["pitch"] - y["pitch"]).mean())
    return out


def fit_f(group, group_data):
    u = group_data
    v = np.array([(z - 0.2) / 0.8 for z, _ in u])[:, None]
    tracks = np.array([low(y, sr, group) for _, y in u])
    t = times[None, :]
    rel = tracks[:, 1] - tracks[:, 1, 0:1]

    def glide(p):
        base, short, hard, slow, lift, tx, ty, curv = p
        x = 1.0 - np.maximum(0.0, 1.0 - v) ** curv
        return base + (short + hard * v) * np.exp(-t / tx) + (slow + lift * x) * np.exp(-t / ty)

    def fall(p):
        init, a, c, b, tau, q = p
        tau = np.maximum(0.02, tau + q * v)
        x = np.exp(-t / tau)
        return (init + a * v) * (x - x[:, :1]) - (c + b * v) * (t - times[0])

    def fit(fn, target, p, lo, hi):
        res = least_squares(lambda p: (fn(p) - target).ravel(), p, bounds=(lo, hi), loss="soft_l1", f_scale=1.0)
        return res.x, np.round(abs(fn(res.x) - target).mean(0), 2)

    base = np.median(tracks[:, 0, -1])
    cf, _ = fit(
        glide,
        tracks[:, 0],
        [base, 4.0, 27.0, 7.0, 13.0, 0.034, 0.186, 2.0],
        [base - 3.0, 0.0, 0.0, 0.0, 0.0, 0.018, 0.12, 0.65],
        [base + 2.0, 28.0, 160.0, 40.0, 38.0, 0.080, 0.37, 4.0],
    )
    ca, _ = fit(
        fall,
        rel,
        [5.0, 5.0, 15.0, 0.0, 0.096, 0.0],
        [0.0, -2.0, 7.0, -4.0, 0.03, -0.05],
        [14.0, 20.0, 30.0, 10.0, 0.38, 0.13],
    )
    return cf, ca


def control(group, group_data):
    u = np.array([low(y, sr, group) for _, y in group_data])
    v = np.array([v for v, _ in group_data])[:, None]

    def loss(p):
        f, glide, vary, tau, s = p
        pred = f * (1.0 + glide * (1.0 - vary + vary * v) * np.exp(-times / tau))
        decay = -8.686 * (times - times[0]) / s
        return np.r_[((pred - u[:, 0]) * 0.65).ravel(), (decay - (u[:, 1] - u[:, 1, :1])).ravel()]

    sol = least_squares(
        loss,
        [u[:, 0, -1].mean(), 0.25, 0.4, 0.10, 0.35],
        bounds=([45, 0.0, 0.0, 0.02, 0.08], [154, 1.0, 1.0, 0.4, 0.70]),
        loss="soft_l1",
        f_scale=2.0,
    )
    return sol.x


ctl = {
    "Tom1": [113.6371, 0.5371, 0.6875, 0.1262, 0.3363],
    "Tom2": [85.5959, 0.6352, 0.6605, 0.1335, 0.2844],
    "Tom3": [81.8882, 0.6112, 0.917, 0.1142, 0.3107],
    "Tom4": [61.9009, 0.4187, 0.9605, 0.2175, 0.3852],
}


def tuned(group):
    if group.startswith("Kdrum"):
        return RockKit(tune=-1.0, decay=0.45, kick_damping=0.7, kick_body=0.13, click=0.67)
    f, glide, vary, tau, s = ctl[group]
    base, life = _TOM[art[group]]
    return RockKit(
        tune=12.0 * np.log2(f / base),
        decay=s / life,
        tom_glide=glide,
        tom_glide_time=tau,
        tom_velocity_glide=vary,
        tom_modes=512,
        tom_damping=0.8,
    )


def calibrate(folder, rows):
    for group in [*ctl, "KdrumL"]:
        subset = [r for r in rows if r["group"] == group]
        data = [(r["velocity"], recording(folder, r)) for r in subset]
        vs = [20 * np.log10(v) for v, _ in data]
        levels = [db(np.mean(x[:4410] ** 2)) for _, x in data]
        slope, level = np.polyfit(vs, levels, 1)
        key = art[group]
        np.testing.assert_allclose([10 ** (level / 20), slope], LEVEL[key], atol=0.0006, rtol=0.0)
        if group in ctl:
            pitch, loss = fit_f(group, data)
            np.testing.assert_allclose(pitch, PITCH[key], atol=0.0002, rtol=0.0)
            np.testing.assert_allclose(loss, LOSS[key], atol=0.0002, rtol=0.0)
            np.testing.assert_allclose(control(group, data), ctl[group], atol=0.0002, rtol=0.0)
        print(group, len(subset), "verified", flush=True)


def evaluate(folder, row, seed, ear):
    name = row["group"]
    tom = name.startswith("Tom")
    x = recording(folder, row)
    ref = features(x, tom)
    if ear:
        target = ear.embed_audio(ref["window"], sr)
    record = dict(
        **row,
        seed=seed,
        level_ref=ref["level"],
        pitch_ref=ref["pitch"].tolist(),
        t95_ref=ref["percent"][1],
        upper_ref=ref["high"],
    )
    for tag, kit in [("default", RockKit()), ("tuned", tuned(name)), ("studio", RockKit(shell_model="studio"))]:
        y = synth(name, row["velocity"], kit, seed + row["id"])
        f = features(y, tom)
        entry = compare(ref, f)
        entry["pitch_path"] = f["pitch"].tolist()
        if ear:
            entry["mert"] = float(ear.embed_audio(f["window"], sr) @ target)
        record[tag] = entry
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("split", choices=["fit", "development", "test", "transfer"])
    parser.add_argument("--seed", type=int, default=451)
    parser.add_argument("--ear", type=Path)
    args = parser.parse_args()
    rows = [r for r in catalog(args.folder) if r["role"] == args.split]
    if args.split == "fit":
        calibrate(args.folder, rows)
        return
    ear = None
    if args.ear:
        import torch
        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(args.ear, device="cpu")
    output = []
    for row in rows:
        rec = evaluate(args.folder, row, args.seed, ear)
        output.append(rec)
        if len(output) % 5 == 0:
            print(len(output), flush=True)
    suffix = "-mert" if ear else ""
    dest = args.folder / f"shells-{args.split}-{args.seed}{suffix}.json"
    dest.write_text(json.dumps(output, indent=2, allow_nan=False))
    for label in ("Tom", "Kdrum"):
        group = [q for q in output if q["group"].startswith(label)]
        if not group:
            continue
        keys = [key for key in group[0]["studio"] if key != "pitch_path"]
        print(label, len(group), keys)
        for tag in ("default", "tuned", "studio"):
            print(tag, np.round([np.mean([abs(r[tag][key]) for r in group]) for key in keys], 3))


if __name__ == "__main__":
    main()
