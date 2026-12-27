"""Evaluate the first pick contact and the subsequent distorted timbre.

Hardware measurements use the synchronized ToneTwist DI and pedal captures.
The optional IDMT dataset1 manifest contains single clean notes only. A
software pedal on both sides is a separate transfer experiment.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import two_stage_audit as ta
from notes import SingleCoilGuitar
from notes.engine import Voice, read_wav
from notes.engine.open_strings import OpenStrings
from scipy.signal import resample_poly

PRE = ta.au.PRE
SIZE = ta.au.SIZE
SR = ta.SR


def sources(index, wide, seed, layout=None):
    """Match the prior extended sympathetic path and apply one pickup after summation."""
    i = int(index)
    wire = 6 - i // 21
    key = ta.OPEN[wire - 1] + i % 21
    params = dict(string=wire)
    v = Voice(440.0 * np.exp2((key - 69) / 12.0), key, 0.55, 0.75, params)
    event = SimpleNamespace(pitch=key, time=0.0, end=v.dur, param=params.get)
    playable = dict(amplified=False, sympathetic=2.0, sympathetic_model="extended")
    factory = SingleCoilGuitar.wide_pick if wide else SingleCoilGuitar.round_pick
    baseline = factory(**playable)
    flex = SingleCoilGuitar.flex_pick(wide=wide, **playable)

    def take(inst):
        lead, main = inst.voice_with_lead(v, ta.ra.CTX, np.random.default_rng(seed + i))
        bank = OpenStrings(inst, [event], SimpleNamespace(seconds=float), ta.ra.CTX, len(main), 0, {})
        bank.excite(0, main, False, event)
        x = np.pad((main + bank.render(main))[: SIZE - PRE], (PRE, 0))
        direct = inst.inserts()[0]
        body = direct.process(x, ta.ra.CTX)
        if lead is not None:
            x[PRE - len(lead) : PRE] = lead
        return body, direct.process(x, ta.ra.CTX)

    if layout is not None:
        _, bare = take(flex)
        _, calibrated = take(SingleCoilGuitar.flex_pick(wide=wide, layout=layout, **playable))
        return dict(flex=bare, calibrated=calibrated)
    old, _ = take(baseline)
    launched, complete = take(flex)
    return dict(fixed=old, modes=launched, flex=complete)


def metrics(dry, wet, keys):
    m = ta.metrics(dry, wet, keys)
    # First 15 ms peak relative to the body of this take, independent of gain.
    level = ta.db(np.mean(wet[:, PRE + 3000 : PRE + 20200] ** 2, axis=1))
    peak = ta.db(np.max(abs(wet[:, PRE : PRE + 720]), axis=1) ** 2)
    m["crest"] = peak - level
    m["lead"] = np.maximum(-60.0, ta.db(np.mean(wet[:, : PRE - 96] ** 2, axis=1)) - level)
    return m


def error(ref, trial):
    diff = {k: abs(ref[k] - v).reshape(len(v), -1).mean(1) for k, v in trial.items()}
    for k in ("edge", "modulation", "crest"):
        diff[k + "_bias"] = (trial[k] - ref[k]).reshape(len(ref[k]), -1).mean(1)
    return diff


def compare(ids, data, wide, seed, *, proxy=False, layout=None):
    keys = [int(ta.OPEN[5 - i // 21] + i % 21) for i in ids]
    rows = [dict(string=6 - int(i) // 21, fret=int(i) % 21, pitch=p) for i, p in zip(ids, keys, strict=True)]
    bank = [sources(i, wide, seed, layout) for i in ids]
    x = data["clean"]
    options = {k: np.stack([b[k] for b in bank]) for k in bank[0]}
    if proxy:
        # The uncalibrated DI gain of another session is unknown. Use
        # identical body RMS for all dry signals before the simulation.
        def reference_level(y):
            return (
                0.09 * y / np.maximum(np.sqrt(np.mean(y[:, PRE + 3600 : PRE + 14400] ** 2, 1, keepdims=True)), 1.0e-10)
            )

        x = reference_level(x)
        options = {k: reference_level(y) for k, y in options.items()}
        data = {"clean": x, "D050": ta.DEVICES["D050"][1].process(x, ta.ra.CTX)}
    for setting, target in data.items():
        ref = metrics(x, target, keys)
        for label, y in options.items():
            wet = y if setting == "clean" else ta.DEVICES[setting][1].process(y, ta.ra.CTX)
            losses = error(ref, metrics(y, wet, keys))
            for j, row in enumerate(rows):
                row.setdefault(setting, {})[label] = {k: float(v[j]) for k, v in losses.items()}
    return rows


def transfer_note(case):
    path = Path(case["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError(f"wrong SHA-256 for {path.name}")
    wire = case["string"]
    fret = case["fret"]
    if not 1 <= wire <= 6 or not 0 <= fret <= 12 or ta.OPEN[wire - 1] + fret != case["pitch"]:
        raise ValueError("invalid transfer string, fret or pitch")
    y, rate = read_wav(path)
    if rate != 44100 or y.shape[0] != 1:
        raise ValueError("expected 44.1 kHz mono")
    x = resample_poly(y[0], 160, 147)
    if len(x) < SIZE - PRE:
        return None
    envelope = np.sqrt(np.mean(x[: len(x) // 48 * 48].reshape(-1, 48) ** 2, axis=1))
    limit = np.percentile(envelope, 97) * 10 ** (-14.0 / 20)
    if limit < 1.0e-7:
        return None
    trigger = int(np.argmax(envelope >= limit)) * 48
    clip = np.pad(x, (PRE, 0))[trigger : trigger + SIZE]
    if len(clip) != SIZE:
        return None
    # Require the known pitch in the direct input alone.
    part = clip[PRE + 2400 : PRE + 16800]
    power = abs(np.fft.rfft(part * np.hanning(len(part)), 32768)) ** 2
    freq = np.fft.rfftfreq(32768, 1 / SR)
    prior = 440.0 * np.exp2((case["pitch"] - 69) / 12.0)
    grid = prior * np.exp2(np.arange(-68, 69) / 1200.0)
    peaks = np.sqrt(np.interp(np.arange(1, 9)[:, None] * grid, freq, power))
    pick = int(np.argmax(peaks.sum(0)))
    ratio = freq / grid[pick]
    harmonic = (abs(ratio - np.rint(ratio)) < 0.2) & (ratio > 0.5)
    if abs(pick - 68) > 50 or power[harmonic].sum() < 0.55 * power.sum():
        return None
    return (6 - wire) * 21 + fret, clip


def job(task):
    return compare(*task[:4], proxy=task[4], layout=task[5] if len(task) > 5 else None)


def run(blocks, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        return [r for t in blocks for r in job(t)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [r for rows in pool.map(job, blocks) for r in rows]


def audit(rodent, drop, split, wide, seed, workers):
    ids, signals = ta.captures(rodent, drop, wide, split)
    tasks = [
        (ids[j : j + 6], {k: y[j : j + 6] for k, y in signals.items()}, wide, seed, False)
        for j in range(0, len(ids), 6)
    ]
    return dict(kind="hardware", seed=seed, wide=wide, split=split, rows=run(tasks, workers))


def transfer(manifest, seed, workers, profiles=None):
    rows = []
    rejected = []
    seen = set()
    if profiles is not None and set(profiles["sources"]).intersection(c["sha256"] for c in manifest):
        raise ValueError("calibration recording reused in the audit")
    for profile in sorted({c["profile"] for c in manifest}):
        good = []
        for c in manifest:
            if c["profile"] != profile:
                continue
            if c["sha256"] in seen:
                raise ValueError("duplicate transfer audio")
            seen.add(c["sha256"])
            block = transfer_note(c)
            if block is None:
                rejected.append(c["member"])
            else:
                good.append(block)
        if not good:
            continue
        ids, x = zip(*good, strict=True)
        cfg = profiles["profiles"][profile] if profiles is not None else None
        wide = cfg["wide"] if cfg else profile.endswith(" HU")
        layout = cfg["layout"] if cfg else None
        tasks = [
            (ids[j : j + 6], dict(clean=np.stack(x[j : j + 6])), wide, seed, True, layout)
            for j in range(0, len(ids), 6)
        ]
        rows.extend(dict(r, profile=profile, wide=wide) for r in run(tasks, workers))
    return dict(kind="software transfer", seed=seed, rejected=rejected, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rodent", type=Path)
    parser.add_argument("--drop", type=Path)
    parser.add_argument("--split", choices=("fit", "dev", "test"), default="test")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--transfer", type=Path)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--seed", type=int, default=919)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.transfer:
        if args.rodent or args.drop or args.wide:
            parser.error("run the software transfer separately")
        profiles = json.loads(args.profiles.read_text()) if args.profiles else None
        report = transfer(json.loads(args.transfer.read_text()), args.seed, args.workers, profiles)
    else:
        if args.profiles:
            parser.error("--profiles requires --transfer")
        if not args.rodent:
            parser.error("provide a ToneTwist folder or transfer manifest")
        report = audit(args.rodent, args.drop, args.split, args.wide, args.seed, args.workers)
    if not report["rows"]:
        parser.error("no supported notes")
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["kind"], len(report["rows"]), len(report.get("rejected", [])))
