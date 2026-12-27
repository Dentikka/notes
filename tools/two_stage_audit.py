"""Audit drive and string interaction against isolated, aligned hardware notes.

Input folders hold local ToneTwist AFx IDMT-GTR2 WAVs only. Dry and Rodent
are read via rodent_audit. Drop Kick uses the three centre settings. No
recorded signal is passed to the source instrument. Run separately for the
first and second guitars and retain the same nominal tuning in all variants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rodent_audit as ra
import round_pick_audit as au
from notes import PedalDrive, SingleCoilGuitar, TwoStageDrive
from notes.engine import Voice
from notes.engine.coil import OPEN
from notes.engine.effects.pedal import _integrated, _pole
from notes.engine.open_strings import OpenStrings
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

SR = ra.SR
# Common recording offsets in samples, determined on the even frets.
# Apply to the references alone. No per-note alignment or gain matching.
DEVICES = {
    "D030": (0, TwoStageDrive.rodent("mild"), PedalDrive.rodent(0.3)),
    "D050": (0, TwoStageDrive.rodent(), PedalDrive.rodent()),
    "D100": (0, TwoStageDrive.rodent("hard"), PedalDrive.rodent(1.0)),
    "normal": (-44, TwoStageDrive.drop_kick(), None),
    "soft": (-43, TwoStageDrive.drop_kick("soft"), None),
    "tense": (-44, TwoStageDrive.drop_kick("tense"), None),
}
DROP = {
    "normal": "bb65b4659f5a4e0a539f56edf3a1e009bd4f6a966136d12f8edcf349b405f1eb",
    "soft": "94047f4caa11b41669764171e6e9026d45db3f38aef5aabee872c94b69fb5bc0",
    "tense": "4fb455dbd5913b5147304a528d45429cae365ca9fba0f06631348ea4ae71b01c",
}


def captures(rodent, drop, wide, split):
    clean = ra.audio(rodent, "clean")
    ids = np.flatnonzero(np.isin(np.arange(126) % 21, au.SPLITS[split]))
    offsets = ra.positions(clean)[int(wide), ids]
    env = ra.logmag(np.sqrt((ra.windows(clean, offsets).reshape(len(ids), 530, 48) ** 2).mean(-1)))
    start = (env >= np.percentile(env, 95, axis=1)[:, None] - 14.0).argmax(1)
    onset = offsets + (start - 40) * 48
    data = {"clean": ra.windows(clean, onset)}
    for name, (lag, _, _) in DEVICES.items():
        if name in DROP:
            if drop is None:
                continue
            path = drop / (name + ".wav")
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != DROP[name]:
                    raise ValueError(f"Check Drop Kick capture {path}")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", wavfile.WavFileWarning)
                rate, z = wavfile.read(path)
            if rate != SR or z.dtype != np.float32 or z.shape != clean.shape:
                raise ValueError("Check sample rate and capture length")
        else:
            z = ra.audio(rodent, name)
        data[name] = ra.windows(z, onset + lag)
    return ids, data


def sources(ids, wide, seed):
    """Same primary vibration for each candidate and the same pickup after summation."""
    pickup = SingleCoilGuitar.wide_pick if wide else SingleCoilGuitar.round_pick
    model = pickup(amplified=False)
    direct = model.inserts()[0]
    clock = SimpleNamespace(seconds=float)
    results = []
    for ix in ids:
        wire = 6 - int(ix) // 21
        pitch = OPEN[wire - 1] + int(ix) % 21
        v = Voice(440.0 * np.exp2((pitch - 69) / 12.0), pitch, 0.55, 0.75, dict(string=wire))
        event = SimpleNamespace(pitch=pitch, time=0.0, end=v.dur, param=v.params.get)
        main = model.voice(v, ra.CTX, np.random.default_rng(seed + int(ix)))

        def response(kind, event=event, main=main):
            source = replace(model, sympathetic=1.0, sympathetic_model=kind)
            bank = OpenStrings(source, [event], clock, ra.CTX, len(main), 0, {})
            bank.excite(0, main, False, event)
            return bank.render(main)

        old = response("standard")
        extra = response("extended")
        results.append(
            [
                np.pad(direct.process(y, ra.CTX)[: au.SIZE - au.PRE], (au.PRE, 0))
                for y in (main, main + old, main + 3 * old, main + 2 * extra)
            ]
        )
    return dict(zip(("dry", "standard", "strong", "extended"), np.moveaxis(results, 1, 0), strict=True))


def db(p):
    return 10.0 * np.log10(np.maximum(1.0e-15, p))


def gaps(x, pitches):
    """Relative energy away from the harmonic series, excluding persistent hum."""
    nominal = 440 * np.exp2((pitches - 69.0) / 12.0)
    n = 15744
    spec = abs(np.fft.rfft(x[:, 5280 : 5280 + n] * np.hanning(n), n=32768, axis=-1)) ** 2
    f = np.fft.rfftfreq(32768, 1 / SR)
    valid = np.ones_like(f, dtype=bool)
    for line in (50.0, 150.0, 250.0, 350.0, 450.0, 550.0):
        valid &= abs(f - line) > 8
    rr = f[None, :] / nominal[:, None]
    inter = (rr > 0.2) & (rr < 4.4) & (abs(rr - np.rint(rr)) > 0.19) & (f >= 62) & (f < 4200.0) & valid
    low = (rr > 0.1) & (rr < 0.75) & (f >= 38.0) & valid
    return np.column_stack(
        [np.maximum(-90.0, db((spec * idx).sum(1) / np.maximum(spec.sum(1), 1.0e-20))) for idx in (inter, low)]
    )


def metrics(dry, x, keys):
    f = au.features(dry, x, keys)
    f["between"] = gaps(x, np.asarray(keys))
    return f


def compare(target, x, ref, trial, *, paired):
    out = {k: abs(ref[k] - v).reshape(len(x), -1).mean(1) for k, v in trial.items()}
    out["edge_bias"] = (trial["edge"] - ref["edge"]).mean(1)
    if paired:
        # Valid only with the recorded input. The source synth uses nominal
        # pitches with independent phases, so there is no samplewise target.
        def relative(a, b):
            return db(((a - b) ** 2).sum(1) / np.maximum((b * b).sum(1), 1.0e-20))

        sos = butter(3, [2500.0, 6000.0], fs=SR, btype="bandpass", output="sos")
        a = x[:, 3200:21230]
        b = target[:, 3200:21230]
        out["residual"] = relative(a, b)
        out["residual_high"] = relative(sosfilt(sos, a), sosfilt(sos, b))
    return out


def single(x, path, sign):
    """Matched control. Retain the same shelves and remove the second clipping stage."""
    p = np.load(path, allow_pickle=False)
    gain, inf, a, f, b, h, t1, bias = p[:8]
    cut, s1, k, s2, t2, dc, trim = p[13:]
    rate = 4 * SR

    def shelf(x, f, db):
        return x + (10.0 ** (db / 20.0) - 1.0) * _pole(x, rate, f)

    z = resample_poly(x, 4, 1, axis=-1)
    u = z - _pole(z, rate, inf)
    u = _pole(shelf(shelf(u, f, a), h, b), rate, t1)
    v = _integrated(10.0 ** (gain / 20.0) * u + bias, 1.0) - np.tanh(bias)
    v = v - _pole(v, rate, dc)
    out = sign * 10.0 ** (trim / 20.0) * _pole(shelf(shelf(v, cut, s1), k, s2), rate, t2)
    return resample_poly(out, 1, 4, axis=-1)


def audit(ids, recorded, wide, seed, controls):
    keys = [int(OPEN[5 - i // 21] + i % 21) for i in ids]
    rows = [dict(string=6 - int(k) // 21, fret=int(k) % 21, pitch=p) for k, p in zip(ids, keys, strict=True)]
    src = sources(ids, wide, seed)
    clean = recorded["clean"]
    for device, target in recorded.items():
        ref = metrics(clean, target, keys)
        table = {}
        if device == "clean":
            for key, x in src.items():
                table[key] = compare(target, x, ref, metrics(x, x, keys), paired=False)
        else:
            lag, fx, old = DEVICES[device]

            def check(dry, x, paired=False, target=target, ref=ref):
                return compare(target, x, ref, metrics(dry, x, keys), paired=paired)

            if controls:
                os = 4 if device in DROP else 2
                path = controls / f"single-{device}-{lag}-0-{os}.npy"
                table["single"] = check(clean, single(clean, path, fx.polarity), True)
            if old:
                table["previous_input"] = check(clean, old.process(clean, ra.CTX), True)
                table["previous"] = check(src["dry"], old.process(src["dry"], ra.CTX))
            table["input"] = check(clean, fx.process(clean, ra.CTX), True)
            for key, x in src.items():
                table[key] = check(x, fx.process(x, ra.CTX))
        for i, row in enumerate(rows):
            row[device] = {key: {k: float(v[i]) for k, v in scores.items()} for key, scores in table.items()}
    return rows


def diagnose(rows):
    """Pool repeated hardware settings *within* a note before comparing models."""
    if not rows or len({(r["string"], r["fret"]) for r in rows}) != len(rows):
        raise ValueError("Expected distinct string/fret pairs from one source")
    groups = {"clean": ["clean"], "rodent": ["D030", "D050", "D100"], "drop": ["normal", "soft", "tense"]}
    report = {}
    for group, settings in groups.items():
        if not any(k in rows[0] for k in settings):
            continue
        candidates = rows[0][settings[0]]
        for before, after in [
            ("standard", "extended"),
            ("strong", "extended"),
            ("dry", "extended"),
            ("previous", "extended"),
            ("previous_input", "input"),
            ("single", "input"),
        ]:
            if before not in candidates:
                continue
            scores = {}
            for name in candidates[before]:
                if name.endswith("_bias"):
                    continue
                pairs = np.array([[[r[m][k][name] for k in (before, after)] for m in settings] for r in rows]).mean(1)
                if not np.all(np.isfinite(pairs)):
                    raise ValueError(f"Nonfinite {name} series")
                delta = pairs[:, 0] - pairs[:, 1]
                ix = np.random.default_rng(4031).integers(len(rows), size=(12000, len(rows)))
                worst = np.argsort(-pairs[:, 1])[:3]
                scores[name] = dict(
                    means=pairs.mean(0).tolist(),
                    wins=int((delta > 0).sum()),
                    improvement=float(delta.mean()),
                    interval=np.percentile(delta[ix].mean(1), [2.5, 97.5]).tolist(),
                    largest_errors=[
                        dict(
                            string=rows[j]["string"],
                            fret=rows[j]["fret"],
                            pitch=rows[j]["pitch"],
                            errors=pairs[j].tolist(),
                        )
                        for j in worst
                    ],
                )
            report[f"{group}/{before}/{after}"] = dict(notes=len(rows), settings=settings, scores=scores)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rodent", type=Path)
    parser.add_argument("--drop", type=Path)
    parser.add_argument("--controls", type=Path)
    parser.add_argument("--source", choices=("round", "wide", "external"), required=True)
    parser.add_argument("--external", type=Path)
    parser.add_argument("--split", choices=("fit", "dev", "test"), default="test")
    parser.add_argument("--seed", type=int, default=919)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, help="Paired intervals and largest discrepancies by string and fret")
    args = parser.parse_args()
    wide = args.source != "round"
    if args.source == "external":
        if not args.external:
            parser.error("Pass an IDMT folder with --external")
        ids, data = au.external(args.external)
    else:
        ids, data = captures(args.rodent, args.drop, wide, args.split)
    rows = []
    for i in range(0, len(ids), 6):
        sl = slice(i, i + 6)
        rows.extend(audit(ids[sl], {k: v[sl] for k, v in data.items()}, wide, args.seed, args.controls))
        print(len(rows), len(ids), flush=True)
    args.out.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    if args.summary:
        args.summary.write_text(json.dumps(diagnose(rows), indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
