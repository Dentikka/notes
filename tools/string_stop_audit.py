"""Gate-conditioned string damping. P2 PalmMute, Guitar-TECHS, CC BY 4.0.

H. Pedroza, W. Abreu, R. M. Corey and I. R. Roman.
https://zenodo.org/records/14963133 . Requires P2_techniques.zip.
Fit on the same frets as nickel_audit. Compare with the same MIDI gate,
velocity, string, seed and amp for both timing models. Also report the
earlier one-second gate separately. This isolates timing from transfer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import coil_palm_audit as ca
import neck_cabinet_audit as nb
import nickel_audit as nk
import numpy as np
from notes import Cabinet, SingleCoilGuitar
from notes.engine import Voice
from notes.engine.coil import OPEN
from notes.engine.nickel import GATE_BRAKE, GATE_LOSS, GATE_START, stop_loss
from scipy.optimize import least_squares

sr = ca.SR


def partials(x, hz, times=None):
    """Estimate four sinusoid pairs in the presence of DC, drift and 60 Hz mains."""
    n = round(np.clip(4.0 / hz, 0.018, 0.052) * sr)
    t = np.arange(n) / sr
    f = 2 * np.pi * t[:, None] * np.r_[60.0, hz * np.arange(1, 5)]
    basis = np.c_[np.ones(n), np.linspace(-1.0, 1.0, n), np.sin(f), np.cos(f)]
    w = np.hanning(n)
    weights = np.linalg.pinv(basis.T @ (w[:, None] * basis)) @ basis.T * w
    if times is None:
        ix = np.arange(0, sr - n, 240)
    else:
        ix = np.clip(np.rint(times * sr - n // 2).astype(int), 0, len(x) - n)
    tt = (ix + n * 0.5) / sr
    amps = x[ix[:, None] + np.arange(n)] @ weights.T
    return tt, 0.5 * (amps[:, 3:7] ** 2 + amps[:, 8:12] ** 2)


def measure(x, freq):
    time, mag = partials(x, freq)
    env = ca.db(mag.sum(1))
    start = int(env[:14].argmax())
    rel = env - env[start]
    stops = []
    for q in (6, 12, 18, 24, 30, 36):
        hits = np.flatnonzero(np.convolve((rel[start:] < -q).astype(int), np.ones(3), "valid") == 3)
        stops.append(time[start + hits[0]] if len(hits) else 1.0)
    return np.array(stops), np.interp(np.arange(20, 601, 10) / 1000.0, time, rel)


def training(raw, slots):
    times = np.array(
        [
            0.01,
            0.02,
            0.03,
            0.04,
            0.05,
            0.06,
            0.08,
            0.10,
            0.12,
            0.15,
            0.18,
            0.22,
            0.26,
            0.3,
            0.38,
            0.48,
            0.56,
            0.67,
            0.78,
            0.9,
            1.0,
            1.1,
            1.2,
            1.4,
            1.6,
            2.0,
            2.5,
            3.0,
        ]
    )
    rows = []
    for _, i, fret, _, gate, start in slots:
        if fret not in ca.FRETS["fit"]:
            continue
        hz = 440 * 2 ** ((OPEN[i] + fret - 69) / 12)
        tt, amps = partials(raw[start : start + sr], hz, times)
        rows.append(dict(string=i + 1, gate=gate, t=tt, ref=ca.db(amps)))
    return rows


def fit(rows):
    # Exclude short MIDI retriggers from fitting only. Evaluate all lengths.
    x = np.arange(0.22, 1.56, 0.055)
    values = []
    for r in rows:
        amp = np.array(r["ref"])[:, 0]
        if r["gate"] < 0.085:
            continue
        obs = np.interp(x * r["gate"], r["t"], amp)
        delta = obs - obs[0]
        values.append([r["string"] - 1, *delta])
    v = np.array(values)
    i = v[:, 0].astype(int)
    target = np.maximum(v[:, 1:], -42.0)
    default = np.array(
        [[3.0, 5.0, 6.0, 11.0, 7.0, 18.0], [0.73, 0.70, 0.70, 0.50, 0.66, 0.23], [96.0, 90.0, 80.0, 65.0, 67.0, 8.0]]
    )

    def err(p):
        start, delay, rate = p.reshape(3, 6)[:, i, None]
        total = start * x + stop_loss(x, delay, rate)
        dif = np.maximum(-(total - total[:, :1]), -42.0) - target
        prior = ((p.reshape(3, 6) - default) * np.array([0.85, 22.0, 0.105])[:, None]).ravel()
        return np.r_[dif.ravel(), prior]

    res = least_squares(
        err,
        default.ravel(),
        bounds=(np.repeat([1.0, 0.04, 2.0], 6), np.repeat([24.0, 1.0, 150.0], 6)),
        loss="soft_l1",
        f_scale=3.0,
    )
    return res.x.reshape(3, 6)


def render(i, fret, dur, seed, mode):
    inst = SingleCoilGuitar.nickel_neck(amplified=False, palm_timing=mode)
    pitch = OPEN[i] + fret
    voice = Voice(440 * 2 ** ((pitch - 69) / 12), pitch, dur, 0.75, dict(string=i + 1, palm_mute=True))
    wave = inst.voice(voice, ca.CTX, np.random.default_rng(seed))
    full = np.pad(wave[:sr], (0, max(0, sr - len(wave))))
    return inst.inserts()[0].process(full, ca.CTX)


def compare(ref, y, hz):
    tt, tone = measure(ref, hz)
    pred, actual = measure(y, hz)
    metrics = ca.score(ca.features(ref, hz), ca.features(y, hz))
    metrics["envelope"] = float(np.mean(abs(np.maximum(-36, tone) - np.maximum(-36, actual))))
    for threshold, ms in zip((6, 12, 18, 24, 30, 36), abs(pred - tt) * 1000, strict=True):
        metrics[f"t{threshold}"] = float(ms)
    return metrics


def audit(args):
    folder = args.folder
    raw, _, slots = nk.read("mute", folder, args.techniques)
    if args.split == "fit":
        rows = training(raw, slots)
        coeff = fit(rows)
        np.testing.assert_allclose(coeff, np.array([GATE_LOSS, GATE_START, GATE_BRAKE]), atol=0.0002, rtol=0.0)
        print("Reproduced from", sum(r["gate"] >= 0.085 for r in rows), "of", len(rows), "training plucks")
    mic = nb.amp("mute", folder, args.techniques)
    cabinet = Cabinet(model="practice", room=0.0)
    ear = None
    if args.ear:
        import torch
        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(args.ear, device="cpu")
    output = []
    for slot, i, fret, _, gate, start in slots:
        if fret not in ca.FRETS[args.split]:
            continue
        row = dict(string=i + 1, fret=fret, slot=slot, duration=gate, models={})
        hz = 440 * 2 ** ((OPEN[i] + fret - 69) / 12)
        ref = {"di": raw[start : start + sr], "mic": mic[start + 43 : start + 43 + sr]}
        row["ref_stop"] = measure(ref["di"], hz)[0].tolist()
        if ear:
            targets = {key: ear.embed_audio(x, sr) for key, x in ref.items()}
        for name, dur, mode in [("long", 1.0, "fret"), ("fret", gate, "fret"), ("gate", gate, "gate")]:
            dry = render(i, fret, dur, args.seed + slot, mode)
            row["models"][name] = {}
            for channel, src in [("di", dry), ("mic", cabinet.process(dry, ca.CTX))]:
                stats = compare(ref[channel], src, hz)
                if ear:
                    stats["mert"] = float(ear.embed_audio(src, sr) @ targets[channel])
                row["models"][name][channel] = stats
        output.append(row)
        if len(output) % 24 == 0:
            print(len(output), flush=True)
    suffix = "-mert" if ear else ""
    name = f"stop-{args.split}-{args.seed}{suffix}.json"
    (folder / name).write_text(json.dumps(output, allow_nan=False))
    for channel in ["di", "mic"]:
        keys = list(output[0]["models"]["gate"][channel])
        print(channel, keys)
        for tag in ("long", "fret", "gate"):
            print(tag, np.round([np.mean([r["models"][tag][channel][k] for r in output]) for k in keys], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("techniques", type=Path)
    parser.add_argument("split", choices=tuple(ca.FRETS))
    parser.add_argument("--seed", type=int, default=551)
    parser.add_argument("--ear", type=Path)
    audit(parser.parse_args())
