"""Evaluate ringing outside the fretted note on ringing and muted guitars.

Data folders under the given renders root:
1227-coil-palm and 1227-neck-response, Guitar-TECHS P2 (CC BY 4.0)
https://zenodo.org/records/14963133
1227-acoustic-touch, Meta Steel Guitar v1.0.1 (CC0)
https://github.com/facebookincubator/Meta-open-sound/releases/tag/meta-steel-guitar-v1.0.1
1227-bass-technique, Jakob Abeßer, IDMT-SMT-Bass (CC BY-NC-ND 4.0)
https://zenodo.org/records/7188892

The residual line test excludes a stopped string's own overtones. It
measures power in open-string bands. Its attribution to bridge motion
is uncertain when the line is also present in the recording noise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import bass_technique_audit as ba
import coil_palm_audit as ca
import neck_cabinet_audit as nb
import nickel_audit as nk
import numpy as np
import steel_audit as sa
from notes import BassGuitar, Cabinet, Note, SingleCoilGuitar, Song, SteelGuitar, Track
from notes.engine import RenderContext
from notes.engine.bass import OPEN as BASS
from notes.engine.coil import OPEN
from notes.engine.mixer import _render_voices


def cases(folder, source, split):
    train = split == "fit"
    if source == "steel":
        sa.D = folder / "1227-acoustic-touch"
        with (sa.D / "steel-v1.0.1.zip").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sa.DIGEST:
                raise ValueError("Steel archive checksum")
        for r, x in sa.read("train" if train else "test"):
            note = Note(r["pitch"], 1.35, sa.V[r["layer"] - 1]).param(string=r["string"])
            yield sa.SR, note, SteelGuitar(attack="prepared"), x[sa.onset(x) :], None
    elif source == "bass":
        path = folder / "1227-bass-technique" / ("fit.json" if train else "held.json")
        for case in json.loads(path.read_text(encoding="utf-8")):
            x, _ = ba.read(case)
            note = Note(case["pitch"], 1.35, 0.70).param(string=case["string"], technique=case["mode"])
            yield ba.SR, note, BassGuitar.articulated(), x, None
    else:
        d = folder / "1227-neck-response"
        palm = folder / "1227-coil-palm"
        raw, _, slots = nk.read(source, d, palm)
        wet = nb.amp(source, d, palm)
        for _, i, fret, _, gate, start in slots:
            if fret not in ca.FRETS[split]:
                continue
            muted = source == "mute"
            note = Note(OPEN[i] + fret, gate if muted else 1.35, 0.75).param(string=i + 1, palm_mute=muted)
            lag = 43 if muted else 37
            yield (
                ca.SR,
                note,
                SingleCoilGuitar.nickel_neck(amplified=False, palm_timing="gate"),
                raw[start : start + 64800],
                wet[start + lag : start + lag + 64800],
            )


def line_levels(x, sr, tuning, wire, pitch):
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    opens = 440 * 2 ** ((np.array(tuning) - 69) / 12)
    reference = ca.db(np.mean(x[: round(0.04 * sr)] ** 2))
    n = round(0.34 * sr)
    t = np.array([0.11, 0.42, 0.80])
    indices = np.rint(t * sr).astype(int)[:, None] + np.arange(n)
    spec = 20 * np.log10(1.0e-12 + abs(np.fft.rfft(x[indices] * np.hanning(n), sr))[:, :1800] * 4 / n)
    levels = {}
    for j, hz in enumerate(opens):
        if j == wire - 1 or abs(hz - max(1, round(hz / f0)) * f0) < max(16, hz * 0.08):
            continue
        pos = round(hz)
        width = 4 if len(tuning) == 6 else 3

        def peak(q, span=width):
            return spec[:, q - span : q + span + 1].max(1)

        level = peak(pos)
        contrast = level - 0.5 * (peak(pos - 13) + peak(pos + 13))
        # Count a strong peak only when the frequency itself agrees.
        offset = spec[:, pos - width : pos + width + 1].argmax(1) - width
        active = (contrast > 9) & (abs(offset) < 3) & (level > -85) & (level - reference > -65)
        levels[j + 1] = [np.maximum(-65.0, level - reference).tolist(), active.tolist()]
    return levels


def tones(x, ref, sr):
    n = round(sr * 0.85)
    f = np.fft.rfftfreq(n, 1 / sr)
    edges = np.geomspace(35.0, 8000.0, 31)

    def spectrum(w):
        p = abs(np.fft.rfft(w[:n] * np.hanning(n))) ** 2
        bins = np.searchsorted(f, edges)
        return np.maximum(-54.0, ca.db(np.add.reduceat(p, bins)[:-1] / p.sum()))

    return float(np.mean(abs(spectrum(x) - spectrum(ref))))


def synth(inst, score, ctx, amount):
    events = score.events_of("source")
    src = replace(inst, sympathetic=amount)
    out = _render_voices(src, events, score.tempo_map(), ctx, ctx.samples(1.35), "source")
    for effect in src.inserts():
        out = effect.process(out[None], ctx)[0]
    return out


def evaluate(folder, source, split, ear=None):
    rows = []
    for index, (sr, note, inst, ref, wet) in enumerate(cases(folder, source, split)):
        score = Song(Track("source", inst)(note), bpm=60, seed=1540 + index, sample_rate=sr).compile()
        event = score.events[0]
        wire = event.param("string")
        ctx = RenderContext(sr, 60.0, seed=score.seed)
        tuning = BASS if source == "bass" else OPEN
        row = dict(
            index=index,
            string=wire,
            pitch=event.pitch,
            gate=float(event.dur),
            measured=line_levels(ref, sr, tuning, wire, event.pitch),
        )
        if ear:
            direct = ear.embed_audio(ref[:sr], sr)
            if wet is not None:
                amped = ear.embed_audio(wet[:sr], sr)
        for tag, amount in [("old", 0.0), ("free", 1.0)]:
            y = synth(inst, score, ctx, amount)
            stats = dict(bands=line_levels(y, sr, tuning, wire, event.pitch), spectral=tones(y, ref, sr))
            if ear:
                stats["mert"] = float(ear.embed_audio(y[:sr], sr) @ direct)
                if wet is not None:
                    amp = Cabinet(model="practice", room=0.0).process(y, ctx)
                    stats["mic"] = float(ear.embed_audio(amp[:sr], sr) @ amped)
            row[tag] = stats
        rows.append(row)
        if len(rows) % 50 == 0:
            print(source, len(rows), flush=True)
    return rows


def summary(rows):
    errors = []
    for r in rows:
        for wire, (target, hits) in r["measured"].items():
            old = abs(np.array(target) - r["old"]["bands"][wire][0])
            free = abs(np.array(target) - r["free"]["bands"][wire][0])
            errors.extend(zip(hits, old, free, strict=True))
    a = np.array(errors)
    result = {"notes": len(rows)}
    for label, idx in [("all", a[:, 0] >= 0), ("distinct", a[:, 0] == 1), ("weak", a[:, 0] == 0)]:
        result[label] = (
            dict(n=int(idx.sum()), old=float(a[idx, 1].mean()), free=float(a[idx, 2].mean())) if idx.any() else {}
        )
    for key in ("spectral", "mert", "mic"):
        if key in rows[0]["old"]:
            result[key] = {n: float(np.mean([r[n][key] for r in rows])) for n in ("old", "free")}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("split", choices=["fit", "test"])
    parser.add_argument(
        "--sources", nargs="+", choices=["steel", "bass", "mute", "single"], default=["bass", "mute", "single", "steel"]
    )
    parser.add_argument("--ear", type=Path)
    args = parser.parse_args()
    ear = None
    if args.ear:
        import torch
        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(args.ear, device="cpu")
    for name in args.sources:
        samples = evaluate(args.folder.parent, name, args.split, ear)
        stats = summary(samples)
        print(name, stats, flush=True)
        suffix = "-mert" if ear else ""
        path = args.folder / f"open-{name}-{args.split}{suffix}.json"
        path.write_text(json.dumps(dict(stats=stats, rows=samples), allow_nan=False))
