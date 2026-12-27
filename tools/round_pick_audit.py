"""Audit an electric pluck before and after the same hardware settings.

ToneTwist AFx, Marco Comunità, CC BY-NC 4.0, IDMT-GTR2 single notes.
https://zenodo.org/records/10455730 and https://zenodo.org/records/10796378.
The dry and hardware channels use a shared onset measured on the dry side.
All synthesized voices use nominal tuning and velocity .75.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import rodent_audit as ra
from scipy.io import wavfile
from scipy.signal import oaconvolve, resample_poly

from notes import Cabinet, PedalDrive, SingleCoilGuitar
from notes.ears import drive_response
from notes.engine import Voice
from notes.engine.coil import OPEN
from notes.engine.effects.speaker import _minimum_phase

SR = ra.SR
SETTINGS = {"normal": "D050", "hard": "D100", "turbo": "M050", "solo": "M100"}
HASHES = {
    "M050": "62d971e06357784aa19432adf6e6be0a4dab15ecd0d3d5171ad335d822ca2dfc",
    "M100": "a86e21171eb8be460fc8e356cebaac39a6f94e1e8ce0e6d92f9b78365283d1f3",
}
SPLITS = {"fit": range(0, 21, 2), "dev": (1, 9, 13, 17), "test": (3, 5, 7, 11, 15, 19), "second": range(21)}
SPLITS.update(wide=range(1, 21, 2), external=range(21))
PRE = 1920
SIZE = 25440
CAB = Cabinet(model="combo", room=0.0)


def read(folder, key):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        if key in HASHES:
            path = folder / (key + ".wav")
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[key]:
                    raise ValueError(f"wrong ToneTwist audio {key}")
            sr, x = wavfile.read(path)
            if sr != SR or x.shape != (443 * SR,) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError("unexpected recording format")
            return x
        return ra.audio(folder.parent / "1227-rodent", key)


def external(folder):
    """Aristides 010, IDMT-SMT-GUITAR 7544110. Standalone dry notes only."""
    manifest = json.loads((folder / "idmt-files.json").read_text())
    paths = {}
    for member, digest in manifest.items():
        path = folder / "idmt" / Path(member).name
        if not path.name.startswith("AR_"):
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"mismatched {path}")
        paths[path.name] = path
    windows = []
    for group, wire in enumerate(("E", "A", "D", "G", "B", "E1")):
        stem = f"AR_{wire}_fret_0-20"
        events = ET.parse(paths[stem + ".xml"]).findall("transcription/event")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            rate, signal = wavfile.read(paths[stem + ".wav"])
        if len(events) != 21 or rate != 44100 or signal.ndim != 1 or signal.dtype.kind != "i":
            raise ValueError("unexpected IDMT material")
        x = resample_poly(signal.astype(float) / 2 ** (signal.dtype.itemsize * 8 - 1), 160, 147)
        for fret, event in enumerate(events):
            key = int(event.findtext("pitch"))
            if key != OPEN[5 - group] + fret:
                raise ValueError("incorrect IDMT fret")
            label = round(float(event.findtext("onsetSec")) * SR)
            start = max(0, label - 4800)
            rms = ra.logmag(np.sqrt(np.mean(x[start : start + 16800].reshape(-1, 48) ** 2, axis=1)))
            trigger = start + int(np.argmax(rms >= np.percentile(rms, 95) - 14)) * 48
            clip = x[trigger - PRE : trigger + SIZE - PRE]
            if len(clip) != SIZE:
                raise ValueError("truncated pluck")
            windows.append(clip)
    return np.arange(126), {"clean": np.stack(windows)}


def recordings(folder, split, keys):
    if split == "external":
        return external(folder)
    clean = read(folder, "clean")
    takes = ra.positions(clean)
    seq = int(split in ("second", "wide"))
    offsets = takes[seq]
    ids = np.flatnonzero(np.isin(np.arange(126) % 21, SPLITS[split]))
    initial = ra.windows(clean, offsets[ids])
    rms = ra.logmag(np.sqrt((initial.reshape(len(ids), 530, 48) ** 2).mean(-1)))
    start = (rms >= np.percentile(rms, 95, axis=1)[:, None] - 14.0).argmax(1)
    onset = offsets[ids] + (start - 40) * 48
    if np.any(onset + int(0.44 * SR) >= np.r_[offsets[1:], len(clean)][ids]):
        raise ValueError("next note overlaps analysis")
    return ids, {"clean": ra.windows(clean, onset), **{k: ra.windows(read(folder, k), onset) for k in keys}}


def synth(index, model, seed):
    i = 5 - int(index) // 21
    pitch = OPEN[i] + int(index) % 21
    v = Voice(440.0 * np.exp2((pitch - 69) / 12), pitch, 0.55, 0.75, dict(string=i + 1))
    y = model.voice(v, ra.CTX, np.random.default_rng(seed + int(index)))
    x = model.inserts()[0].process(y, ra.CTX)
    return np.pad(x[: SIZE - PRE], (PRE, 0))


def control(folder):
    """Match the earlier middle pickup with one level and one smooth EQ.

    Learn an 11-band curve on training notes only. Share it across all
    strings and frets. No per-note gain matching on evaluation data.
    """
    ids, data = recordings(folder, "fit", [])
    dry = data["clean"]
    old = SingleCoilGuitar(amplified=False, pickup="middle")
    y = np.stack([synth(k, old, 271) for k in ids])
    n = 16384
    f = np.fft.rfftfreq(n, 1 / SR)
    edges = np.geomspace(65.0, 12000.0, 12)

    def bands(wave):
        segment = wave[:, PRE : PRE + n]
        p = abs(np.fft.rfft(segment * np.hanning(n))) ** 2
        q = np.add.reduceat(p, np.searchsorted(f, edges), axis=-1)[:, :-1]
        return 0.5 * ra.logmag(q)

    def level(wave):
        return 0.5 * ra.logmag(np.mean(wave[:, PRE + 2400 : PRE + 15840] ** 2, axis=1))

    level_only = np.median(level(dry) - level(y))
    # Ignore bands with no appreciable excitation on either side.
    # Otherwise the 80 Hz gain is set by the noise floor of the treble strings.
    target, actual = bands(dry), bands(y)
    peak = np.maximum(target, actual)
    active = peak > peak.max(1, keepdims=True) - 48.0
    median = np.array(
        [
            np.median(err[use]) if use.any() else level_only
            for err, use in zip((target - actual).T, active.T, strict=True)
        ]
    )
    diff = np.diff(np.eye(len(median)), axis=0)
    counts = active.sum(0)
    eq = np.linalg.solve(np.diag(counts + 1.0) + 2.0 * diff.T @ diff, counts * median + level_only)
    eq = np.clip(eq, -35.0, 15.0)
    knots = np.sqrt(edges[:-1] * edges[1:])
    kernel = response(knots, eq)
    eq += np.median(level(dry) - level(oaconvolve(y, kernel[None, :], axes=-1)[:, :SIZE]))
    result = dict(hz=knots.tolist(), db=eq.tolist(), level=float(level_only))
    (folder / "control.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)
    return result


def response(knots, eq):
    amp = 10.0 ** (np.interp(np.fft.rfftfreq(8192, 1.0 / SR), knots, eq) / 20.0)
    return _minimum_phase(amp)[:4096]


def sources(folder, ids, seed, *, wide=False):
    params = json.loads((folder / "control.json").read_text())
    old = SingleCoilGuitar(amplified=False, pickup="middle")
    new = SingleCoilGuitar.round_pick(amplified=False)
    y = np.stack([synth(k, old, seed) for k in ids])
    kernel = response(params["hz"], params["db"])
    result = dict(
        middle=y * 10.0 ** (params["level"] / 20.0),
        eq=oaconvolve(y, kernel[None, :], axes=-1)[:, :SIZE],
        static=np.stack([synth(k, replace(new, harmonic_motion=0.0), seed) for k in ids]),
        round=np.stack([synth(k, new, seed) for k in ids]),
    )
    if wide:
        second = SingleCoilGuitar.wide_pick(amplified=False)
        result["wide"] = np.stack([synth(k, second, seed) for k in ids])
    return result


def features(dry, y, pitches):
    desc = ra.descriptors(y)
    partials = []
    strokes = y[:, PRE : PRE + 1680]
    f = np.fft.rfftfreq(2048, 1.0 / SR)
    power = abs(np.fft.rfft(strokes * np.hanning(1680), 2048, axis=-1)) ** 2
    transient = 0.5 * ra.logmag(power[:, (f >= 2500.0) & (f < 6000.0)].sum(1) / power.sum(1))
    for j, key in enumerate(pitches):
        z = drive_response(dry[j, PRE:], y[j, PRE:], SR, 440.0 * 2 ** ((key - 69) / 12))
        partials.append(np.maximum(-50.0, z.output_db))
    h = np.stack(partials)
    parity = 0.5 * ra.logmag((10.0 ** (h[:, :, 1::2] / 10.0)).sum(-1) / (10.0 ** (h[:, :, ::2] / 10.0)).sum(-1))
    return dict(
        spectrum=desc[:, :, :24],
        level=desc[:, :, -1],
        edge=desc[:, :, -2],
        attack=transient,
        harmonics=h,
        parity=parity,
        modulation=ra.modulation(y),
    )


def metrics(rows, section, source, ref, trial):
    for i, r in enumerate(rows):
        stat = {k: float(np.mean(abs(trial[k][i] - ref[k][i]))) for k in ref}
        stat["edge_bias"] = float(np.mean(trial["edge"][i] - ref["edge"][i]))
        stat["attack_bias"] = float(trial["attack"][i] - ref["attack"][i])
        r.setdefault(section, {})[source] = stat


def eval_block(folder, ids, data, modes, seed, ear=None, *, wide=False):
    rows = [dict(string=6 - int(k) // 21, fret=int(k) % 21, pitch=int(OPEN[5 - int(k) // 21] + k % 21)) for k in ids]
    pitches = [r["pitch"] for r in rows]
    dry = data["clean"]
    generated = sources(folder, ids, seed, wide=wide)
    ref = features(dry, dry, pitches)
    for name, y in generated.items():
        metrics(rows, "clean", name, ref, features(y, y, pitches))
    if ear and not modes:
        for j, row in enumerate(rows):
            target = ear.embed_audio(dry[j, PRE : PRE + 19200], SR)
            for name, y in generated.items():
                row["clean"][name]["mert"] = float(ear.embed_audio(y[j, PRE : PRE + 19200], SR) @ target)
    for mode in modes:
        pedal = PedalDrive.rodent(1.0, 0.5) if mode == "hard" else PedalDrive.rodent(mode=mode)
        target = data[SETTINGS[mode]]
        ref = features(dry, target, pitches)
        amped = CAB.process(target, ra.CTX)
        mic = features(dry, amped, pitches)
        paths = {**generated, "input": dry}
        if mode in ("turbo", "solo"):
            match = json.loads((folder / "modes.json").read_text())[SETTINGS[mode]]["match"]
            base = PedalDrive.rodent()
            matched = replace(base, trim_db=base.trim_db + match)
            metrics(rows, mode, "level_matched", ref, features(dry, matched.process(dry, ra.CTX), pitches))
        if ear:
            vectors = [ear.embed_audio(x[PRE : PRE + 19200], SR) for x in target]
        for name, x in paths.items():
            output = pedal.process(x, ra.CTX)
            metrics(rows, mode, name, ref, features(x, output, pitches))
            cabinet = CAB.process(output, ra.CTX)
            metrics(rows, mode + "_cab", name, mic, features(x, cabinet, pitches))
            if ear:
                for j, row in enumerate(rows):
                    row[mode][name]["mert"] = float(ear.embed_audio(output[j, PRE : PRE + 19200], SR) @ vectors[j])
    return rows


def summary(rows):
    return {
        k: {
            name: {metric: round(float(np.mean([r[k][name][metric] for r in rows])), 4) for metric in fields}
            for name, fields in block.items()
        }
        for k, block in rows[0].items()
        if isinstance(block, dict)
    }


def run(folder, split, modes, seed, ear):
    if split == "external":
        modes = []
    ids, data = recordings(folder, split, [SETTINGS[m] for m in modes])
    rows = []
    for start in range(0, len(ids), 12):
        block = slice(start, start + 12)
        rows += eval_block(
            folder,
            ids[block],
            {k: v[block] for k, v in data.items()},
            modes,
            seed,
            ear,
            wide=split in ("wide", "external"),
        )
        if len(rows) % 36 == 0:
            print(split, len(rows), flush=True)
    stats = summary(rows)
    for key, by_source in stats.items():
        print(
            key,
            {
                n: [round(v[field], 2) for field in ("spectrum", "harmonics", "edge", "modulation")]
                for n, v in by_source.items()
            },
        )
    suffix = "-mert" if ear else ""
    (folder / f"round-{split}-{seed}{suffix}.json").write_text(
        json.dumps(dict(metrics=stats, rows=rows), allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("split", choices=["control", *SPLITS])
    p.add_argument("--seed", type=int, default=228)
    p.add_argument("--modes", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    p.add_argument("--ear", type=Path)
    args = p.parse_args()
    if args.split == "control":
        control(args.folder)
    else:
        ear = None
        if args.ear:
            import torch

            from notes.ears.mert import MertEar

            torch.set_num_threads(2)
            ear = MertEar(args.ear, device="cpu")
        run(args.folder, args.split, args.modes, args.seed, ear)
