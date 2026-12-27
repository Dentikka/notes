"""Calibrate and test a procedural grand on individual Salamander strikes.

Source: Alexander Holm, Salamander Grand Piano V3, CC BY 3.0.
https://github.com/sfzinstruments/SalamanderGrandPiano/tree/3382bf9496bba2486f5ab0de55a264d1dfc38404
The FLAC files and Data/notes.txt and Data/region.txt are analysis inputs
only. Read stereo energy per channel. Separate held-out keys before any
velocity subdivision. Derive one global level adjustment per model on fit
strikes and do not rescale individual keys. No reference sound, onset,
or measured phase enters the renderer. Requires PyAV for the audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
from notes import Piano
from notes.engine import RenderContext, Voice
from notes.engine.grand import DROP, GAIN, KEYS, RATE, STIFFNESS, action, design


def controls(key):
    mass, felt = action(key)
    return dict(
        hammer_mass_scale=mass,
        felt_stiffness_scale=felt,
        stiffness=float(np.exp(np.interp(key, KEYS, np.log(STIFFNESS)))),
    )


def inventory(folder):
    notes = (folder / "Data/notes.txt").read_text(encoding="utf-8-sig")
    regions = (folder / "Data/region.txt").read_text(encoding="utf-8-sig")
    layers = {int(i): (int(lo), int(hi)) for i, lo, hi in re.findall(r'vel_(\d+)\.txt" lovel=(\d+) hivel=(\d+)', notes)}
    keys = {key: int(midi) for midi, key in re.findall(r"pitch_keycenter=(\d+) sample=(.*?)\$VEL", regions)}
    rows = json.loads((folder / "checked.json").read_text())
    seen = set()
    for r in rows:
        layer = r["layer"]
        midi = r["pitch"]
        midrange = sum(layers[layer]) / 254.0
        split = "test" if midi % 6 == 0 else "fit" if layer in (1, 3, 5, 7, 9, 11, 13, 16) else "dev"
        m = re.fullmatch(r"Samples/([A-G]#?\d+)v(\d+)\.flac", r["path"])
        if (
            not m
            or keys[m[1]] != midi
            or int(m[2]) != layer
            or r["split"] != split
            or r["velocity"] != midrange
            or (midi, layer) in seen
        ):
            raise ValueError(f"wrong mapping {r['path']}")
        with (folder / r["path"]).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != r["sha256"]:
                raise ValueError(f"wrong hash {r['path']}")
        seen.add((midi, layer))
    if seen != {(p, k) for p in range(21, 109, 3) for k in range(1, 17)}:
        raise ValueError("incomplete keyboard")
    return rows


def read_note(path):
    blocks = []
    with av.open(str(path)) as clip:
        stream = clip.streams.audio[0]
        for frame in clip.decode(stream):
            assert frame.sample_rate == 48000
            x = frame.to_ndarray()
            if not frame.format.is_planar:
                x = x.reshape(-1, len(frame.layout.channels)).T
            assert x.shape[0] == 2 and x.dtype.kind == "i"
            blocks.append(x.astype(float) / 2 ** (x.itemsize * 8 - 1))
            if sum(q.shape[1] for q in blocks) >= 48000 * 3:
                break
    return np.concatenate(blocks, axis=1)


SR = 48000
WINDOWS = (
    (0.0, 0.025),
    (0.025, 0.075),
    (0.075, 0.16),
    (0.16, 0.3),
    (0.30, 0.5),
    (0.50, 0.75),
    (0.75, 1.0),
    (1.0, 1.4),
    (1.4, 1.9),
)
BINS = (
    25.0,
    48.0,
    82.0,
    125.0,
    180.0,
    250.0,
    350.0,
    500.0,
    710.0,
    1000.0,
    1410.0,
    2000.0,
    2820.0,
    4000.0,
    5600.0,
    8000.0,
    11300.0,
    15700.0,
)


def power_db(p):
    return 10.0 * np.log10(np.maximum(1.0e-16, p))


def onset(x):
    y = x[:, : 48 * 300]
    rms = np.sqrt((y.reshape(len(y), -1, 48) ** 2).mean((0, 2)))
    return int(np.argmax(rms > 0.055 * rms.max())) * 48


def features(x, key):
    x = np.atleast_2d(x).astype(float)
    start = onset(x)
    x = x[:, start:]
    if x.shape[1] < round(1.9 * SR):
        raise ValueError(f"not enough audio {key}")
    f0 = 440.0 * 2 ** ((key - 69) / 12)
    out = []
    for lo, hi in WINDOWS:
        seg = x[:, round(lo * SR) : round(hi * SR)]
        n = 32768
        win = np.hanning(seg.shape[1])
        p = 2 * (abs(np.fft.rfft(seg * win, n)) ** 2).mean(0) / (n * (win @ win))
        f = np.fft.rfftfreq(n, 1 / SR)
        bins = np.searchsorted(f, BINS)
        bands = np.add.reduceat(p, bins)[:-1]
        hz = np.arange(1, 13) * f0
        # Coarse partial power around the nominal harmonic, allowing
        # positive inharmonicity but excluding the next lower partial.
        left = np.searchsorted(f, hz - np.maximum(f0 * 0.30, hz * 0.028))
        r = np.searchsorted(f, hz + np.maximum(f0 * 0.40, hz * 0.09))
        h = np.array([p[a:b].sum() for a, b in zip(left, r, strict=True)])
        top = p[(f > 4000.0) & (f < 14000.0)].sum()
        out.append(np.r_[power_db(p.sum()), power_db(top), power_db(h), power_db(bands)])
    return np.array(out)


def state(key, v, sr=48000):
    from notes.engine.hammer import struck_string

    s = {}
    struck_string(
        440.0 * 2 ** ((key - 69) / 12.0),
        512,
        sr,
        v,
        **controls(key),
        radiation=True,
        ring_method="blocks",
        _modal_state=s,
    )
    return s


def pressure(x, f0, b, shift):
    # Estimate modal RMS at the stretched ridges. Reject unsupported
    # cells later using a local spectral floor.
    h = np.arange(1.0, 65.0)
    expected = f0 * 2.0 ** (shift / 1200.0) * h * np.sqrt((1.0 + b * h * h) / (1.0 + b))
    width = np.minimum(0.29 * np.gradient(expected), np.maximum(17.0, 0.016 * expected))
    x = x[:, onset(x) :]
    n = 16384
    f = np.fft.rfftfreq(n, 1.0 / SR)
    start, stop = (np.searchsorted(f, desired) for desired in [expected - width, expected + width])
    outer, inner = (np.searchsorted(f, desired) for desired in [expected - width * 1.65, expected + width * 1.65])
    samples = []
    for t in TIMES:
        count = round(min(0.075, t * 0.89) * SR)
        count = min(count, n // 2)
        mid = round(t * SR)
        y = x[:, mid - count : mid + count]
        w = np.hanning(y.shape[1])
        p = 2 * (abs(np.fft.rfft(y * w, n)) ** 2).mean(0) / (n * (w @ w))
        cs = np.r_[0.0, np.cumsum(p)]
        energy = np.maximum(0.0, cs[stop] - cs[start])
        background = np.maximum(0.0, cs[inner] - cs[outer] - energy) / 0.65
        samples.append([power_db(energy), power_db(background)])
    return np.stack(samples, axis=-1).transpose(1, 2, 0)


TIMES = np.array([0.025, 0.060, 0.125, 0.23, 0.36, 0.55, 0.80, 1.10, 1.45, 1.78])
CENTS = np.array([-20.0, -10.7, -8.0, -3.5, -1.4, -2.6, 1.8, 0.3, 3.2, 3.2, 7.4, 9.6, 8.7, 19.2, 38.3, 44.0])


def capture(folder, rows):
    results = []
    for row in rows:
        key = row["pitch"]
        vel = row["velocity"]
        s = state(key, vel)
        wave = read_note(folder / row["path"])
        b = controls(key)["stiffness"]
        level = pressure(wave, 440.0 * 2 ** ((key - 69) / 12.0), b, np.interp(key, KEYS, CENTS))
        for i, (hz, amp, t60) in enumerate(zip(s["frequencies"], s["amplitude"], s["t60"], strict=True)):
            if hz > 14800:
                continue
            base = 20.0 * np.log10(max(1.0e-9, amp * 0.45 / np.sqrt(2.0)))
            results.append([key, vel, i + 1, hz, base, 60.0 / t60, *level[i, :, 0], *level[i, :, 1]])
    return np.array(results)


def solve(rows):
    key, vel, h, hz, base, stock = rows[:, :6].T
    target = rows[:, 6:16]
    noise = rows[:, 16:]
    g, r, d = design(key, vel, h, hz)
    mask = (base > -111.0) & (hz < 11800.0) & (h <= 42.0)
    # The first short window has more spectral leakage. Weak, unsupported
    # peaks cannot set a lifetime, especially at the top of the keyboard.
    floor = np.clip((target + 85.0) / 31.0, 0.015, 1.0)
    confidence = np.clip((target - noise + 1.0) / 11.0, 0.035, 1.0)
    early = np.clip((target[:, :3].max(1) + 89) / 40.0, 0.15, 1.0)
    weight = mask[:, None] * floor * confidence * early[:, None] * np.minimum(1.0, 4.0 / h[:, None])
    weight[:, 0] *= 1.5
    # Treat a later disappearance as an upper bound; suppress arbitrary
    # values in unobservably quiet bins.
    prior = np.minimum(stock, 42.0 + hz * 0.002)
    y = (target - base[:, None] + prior[:, None] * TIMES).T.ravel()
    x = np.concatenate([np.column_stack([g, -t * r, (np.exp(-t / 0.16) - 1.0) * d]) for t in TIMES])
    w = weight.T.ravel()
    keep = w > 0.0005
    y, x, w = y[keep], x[keep], w[keep]
    regularizer = np.diag(np.r_[np.full(g.shape[1], 1.8), np.full(r.shape[1], 2.2), np.full(d.shape[1], 2.0)])
    coeff = np.zeros(x.shape[1])
    for step in range(12):
        aw = x.T * (w if step == 0 else w / np.hypot(1.0, (x @ coeff - y) / 4.0))
        coeff = np.linalg.solve(aw @ x + regularizer, aw @ y)
    return np.split(coeff, [g.shape[1], g.shape[1] + r.shape[1]])


def instruments():
    return dict(
        base=Piano(model="hammer_damped", ring_method="blocks"),
        action=Piano.grand(undamped_from=None, damper_model="legacy", grand_body=0.0, register_model="scaled"),
        strings=Piano.grand(undamped_from=None, damper_model="legacy", grand_body=0.0),
        grand=Piano.grand(undamped_from=None, damper_model="legacy"),
    )


def synth(inst, key, v, sr=48000):
    a = Voice(440.0 * 2 ** ((key - 69) / 12.0), key, 2.0, v, {})
    return inst.voice(a, RenderContext(sr, 80.0), np.random.default_rng(42))


def errors(test, ref, trim):
    # Per-window spectrum in broad log-spaced bands, excluding floor.
    def spectrum(q):
        return np.maximum(-48.0, q[:, :, 14:] - q[:, :, :1])

    diff = abs(spectrum(test) - spectrum(ref)).mean(2)

    def edge(q):
        return np.maximum(-55.0, q[:, :, 1] - q[:, :, 0])

    def partials(q):
        return np.maximum(-48.0, q[:, :, 2:14] - q[:, :, :1])

    def profile(q):
        return np.maximum(-45.0, q[:, :, 0] - q[:, 1:2, 0])

    attack = test[:, :2, 0] - ref[:, :2, 0] + trim
    return dict(
        level=abs(attack).mean(1),
        onset=diff[:, 0],
        early=diff[:, 1:4].mean(1),
        attack_drop=abs((test[:, 0, 0] - test[:, 2, 0]) - (ref[:, 0, 0] - ref[:, 2, 0])),
        balance=abs(test[:, 2, 0] - ref[:, 2, 0] + trim),
        late=diff[:, 4:7].mean(1),
        high=abs(edge(test) - edge(ref))[:, :5].mean(1),
        high_attack=abs(edge(test) - edge(ref))[:, :2].mean(1),
        harmonics=abs(partials(test) - partials(ref))[:, 1:5].mean((1, 2)),
        decay=abs(profile(test) - profile(ref))[:, 2:7].mean(1),
    )


def one_row(args):
    folder, row = args
    key = row["pitch"]
    vel = row["velocity"]
    x = read_note(folder / row["path"])
    result = dict(reference=features(x, key), labels=[key, vel, row["layer"]])
    for name, model in instruments().items():
        result[name] = features(synth(model, key, vel), key)
    return result


def collect(folder, rows, workers):
    out = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for record in pool.map(one_row, [(folder, row) for row in rows]):
            out.append(record)
            if len(out) % 30 == 0:
                print(len(out), flush=True)
    return {key: np.array([q[key] for q in out]) for key in out[0]}


def summarize(folder, fit, held):
    summaries = {}
    pitch, _, layer = held["labels"].T
    for label, idx in [
        ("all", pitch > 0),
        ("bass", pitch < 48),
        ("middle", (pitch >= 48) & (pitch < 72)),
        ("treble", pitch >= 72),
    ]:
        keys = np.unique(pitch[idx])
        # Resample keys with all sixteen velocities kept together.
        draws = np.random.default_rng(42).integers(len(keys), size=(3000, len(keys)))
        stats = {}
        for name in instruments():
            trim = np.median(fit["reference"][:, 1, 0] - fit[name][:, 1, 0])
            metric = errors(held[name], held["reference"], trim)
            if name == "base":
                base = metric
            summary = dict(strikes=int(sum(idx)), trim=float(trim), keys=keys.astype(int).tolist())
            for key, vals in metric.items():
                difference = vals - base[key]
                clusters = np.array([difference[pitch == p].mean() for p in keys])
                ci = np.percentile(clusters[draws].mean(1), [2.5, 97.5])
                summary[key] = dict(
                    mean=float(np.mean(vals[idx])), wins=int(np.sum(difference[idx] < 0)), delta95=ci.tolist()
                )
            soft = idx & (layer == 2)
            loud = idx & (layer == 15)
            if not np.array_equal(pitch[soft], pitch[loud]):
                raise ValueError("inconsistent velocity order")
            level = held[name][:, 1, 0] - held["reference"][:, 1, 0]
            summary["swing_db"] = float(np.mean(abs(level[soft] - level[loud])))
            print(label, name, [round(summary[k]["mean"], 2) for k in metric], flush=True)
            stats[name] = summary
        summaries[label] = stats
    (folder / "held-summary.json").write_text(json.dumps(summaries, allow_nan=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("mode", choices=("fit", "test"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    folder = args.folder
    rows = inventory(folder)
    current = [r for r in rows if r["split"] == args.mode]
    if args.mode == "fit":
        params = solve(capture(folder, current))
        for found, stored in zip(params, (GAIN, RATE, DROP), strict=True):
            np.testing.assert_allclose(found, stored, atol=0.00001, rtol=0.0)
        print("Reproduced the pressure and loss fit", flush=True)
    results = collect(folder, current, args.workers)
    np.savez(folder / f"final-{args.mode}.npz", **results)
    if args.mode == "test":
        print(list(errors(results["base"], results["reference"], 0.0)))
        with np.load(folder / "final-fit.npz") as data:
            summarize(folder, dict(data), results)


if __name__ == "__main__":
    main()
