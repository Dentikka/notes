"""Practice combo response calibrated on P2 ringing and muted guitar DI and microphone pairs.

H. Pedroza, W. Abreu, R.M. Corey and I.R. Roman, Guitar-TECHS (CC BY 4.0).
https://zenodo.org/records/14963133 . Requires the data layout of nickel_audit.
Only the calibration frets enter the transfer fit. The measured dry source
is used separately to isolate the cabinet error from the string error.
"""

from __future__ import annotations

import argparse
import io
import json
import warnings
import zipfile
from pathlib import Path

import coil_palm_audit as ca
import nickel_audit as nk
import numpy as np
from notes import Cabinet, SingleCoilGuitar
from notes.engine.coil import OPEN
from notes.engine.dsp import biquad
from notes.engine.effects.combo import PRACTICE_BASS, PRACTICE_CUTOFF, PRACTICE_GAIN, PRACTICE_PEAKS
from scipy.io import wavfile
from scipy.optimize import least_squares

sr = ca.SR


def amp(part, d, palm):
    archive = d / "P2_singlenotes.zip" if part == "single" else palm / "P2_techniques.zip"
    name = {"single": "allsinglenotes", "mute": "PalmMute", "vib": "Vibrato"}[part]
    with zipfile.ZipFile(archive) as z:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            rate, y = wavfile.read(io.BytesIO(z.read(archive.stem + "/audio/micamp/micamp_" + name + ".wav")))
        if rate != sr:
            raise ValueError("Unexpected microphone sample rate")
        if y.ndim == 2:
            if y.shape[1] != 2 or not np.array_equal(y[:, 0], y[:, 1]):
                raise ValueError("Expected dual mono")
            y = y[:, 0]
        return y.astype(np.float32) / (2.0 ** (y.itemsize * 8 - 1)) if y.dtype.kind == "i" else y


def training(d, palm):
    out = []
    for part in ["single", "mute"]:
        x, _, slots = nk.read(part, d, palm)
        y = amp(part, d, palm)
        n = 4096
        taper = np.hanning(n)
        collection = []
        for _, _, f, _, _, a in slots:
            if f not in ca.FRETS["fit"]:
                continue
            lag = 37 if part == "single" else 43
            # The first window includes the attack, including the pick's broadband energy.
            start = max(0, a - 1200)
            end = a + (sr if part == "single" else sr // 3)
            idx = start + np.arange(0, end - start - n, n // 2)[:, None] + np.arange(n)
            u = np.fft.rfft(x[idx] * taper)
            w = np.fft.rfft(y[idx + lag] * taper)
            collection.append(np.stack([abs(u) ** 2, abs(w) ** 2, u.conj() * w]).sum(1))
        out.append(np.sum(collection, axis=0))
    return np.array(out)


def amp_fit(data):
    f = np.fft.rfftfreq(4096, 1 / sr)
    arrays = []
    for a, b, c in data:
        coh = (abs(c) ** 2 / (a * b)).real
        gain = 20 * np.log10(abs(c / a))
        ok = (coh > 0.65) & (f >= 80.0) & (f < 4050.0)
        arrays.append(np.array([f[ok], gain[ok], coh[ok]]))
    x, target, confidence = np.hstack(arrays)
    knots = np.array(
        [103.0, 135.0, 193.0, 268.0, 321.0, 435.0, 615.0, 818.0, 1090.0, 1320.0, 1680.0, 2210.0, 2720.0, 3440.0]
    )
    z = np.exp(-2j * np.pi * x / sr)
    z2 = z * z
    weights = np.sqrt(confidence / np.maximum(x / 700.0, 0.18))

    def error(p):
        shift, bass, cut = p[:3]
        centres, qs, gains = p[3:].reshape(-1, 3).T
        w = 2 * np.pi * centres / sr
        a = np.sin(w) / (2 * qs)
        amp = 10.0 ** (gains / 40.0)
        mid = (1.0 + z2) - 2.0 * np.cos(w[:, None]) * z
        u = a[:, None] * (1.0 - z2)
        response = 20 * np.log10(abs((mid + u * amp[:, None]) / (mid + u / amp[:, None]))).sum(0) + shift
        for kind, corner, q in [("highpass", bass, 0.78), ("lowpass", cut, 0.5412), ("lowpass", cut, 1.3066)]:
            b, a = biquad(kind, corner, sr, q)
            response += 20 * np.log10(abs((b[0] + b[1] * z + b[2] * z2) / (1.0 + a[1] * z + a[2] * z2)))
        return np.r_[
            (response - target) * weights,
            0.20 * gains,
            0.09 * qs,
            (centres / knots - 1.0) * 7.0,
            (cut - 3570.0) / 200.0,
        ]

    def vector(init, factor, q, g):
        return np.r_[init, np.array([[f * factor, q, g] for f in knots]).ravel()]

    res = least_squares(
        error,
        vector([0.5, 97.0, 3570.0], 1.0, 2.0, 0.0),
        bounds=(vector([-6.0, 65.0, 2800.0], 0.89, 0.55, -12.0), vector([6.0, 146.0, 4180.0], 1.11, 14.0, 10.0)),
        loss="soft_l1",
        f_scale=1.5,
        max_nfev=170,
    )
    return res.x


def evaluate(args, part, ear):
    x, _, slots = nk.read(part, args.folder, args.techniques)
    y = amp(part, args.folder, args.techniques)
    old = Cabinet(model="combo", room=0.0)
    new = Cabinet(model="practice", room=0.0)
    a = SingleCoilGuitar(pickup="neck", amplified=False, palm_model="contact")
    b = SingleCoilGuitar.nickel_neck(amplified=False)
    result = []
    for slot, i, fret, _, _, start in slots:
        if part != "vib" and fret not in ca.FRETS[args.split]:
            continue
        # Coarse common recording latency for each take. No per-note fitting.
        offset = start + (37 if part == "single" else 43)
        mic = y[offset : offset + sr]
        freq = 440 * 2 ** ((OPEN[i] + fret - 69) / 12)
        ref = ca.features(mic, freq)
        if ear:
            target = ear.embed_audio(mic, sr)
        dry = x[start : start + sr].astype(float)
        base = nk.synth(a, part, i, fret, slot, args.seed)
        nickel = nk.synth(b, part, i, fret, slot, args.seed)
        row = dict(slot=slot, string=i + 1, fret=fret)
        for tag, src, cab in [
            ("recorded_combo", dry, old),
            ("recorded_practice", dry, new),
            ("old_combo", base, old),
            ("nickel_combo", nickel, old),
            ("nickel_practice", nickel, new),
        ]:
            out = cab.process(src, ca.CTX)
            features = ca.features(out, freq)
            row[tag] = ca.score(ref, features)
            row[tag]["trim"] = float(features["level"] - ref["level"])
            if ear and tag in ("old_combo", "nickel_combo", "nickel_practice"):
                row[tag]["mert"] = float(ear.embed_audio(out, sr) @ target)
        result.append(row)
        if len(result) % 24 == 0:
            print(part, len(result), flush=True)
    suffix = "-mert" if ear else ""
    (args.folder / f"practice-{part}-{args.split}-{args.seed}{suffix}.json").write_text(
        json.dumps(result, allow_nan=False)
    )
    print(part, len(result), list(result[0]["nickel_practice"]))
    for tag in ("recorded_combo", "recorded_practice", "old_combo", "nickel_combo", "nickel_practice"):
        print(tag, np.round([np.mean([r[tag][k] for r in result]) for k in result[0][tag]], 3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("techniques", type=Path)
    parser.add_argument("split", choices=(*ca.FRETS, "transfer"))
    parser.add_argument("--seed", type=int, default=551)
    parser.add_argument("--ear", type=Path)
    args = parser.parse_args()
    if args.split == "fit":
        found = amp_fit(training(args.folder, args.techniques))
        expected = np.r_[PRACTICE_GAIN, PRACTICE_BASS, PRACTICE_CUTOFF, np.array(PRACTICE_PEAKS).ravel()]
        np.testing.assert_allclose(found, expected, rtol=0.0, atol=0.0002)
        print("Reproduced cabinet filters", flush=True)
        return
    ear = None
    if args.ear:
        import torch
        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(args.ear, device="cpu")
    for part in ["vib"] if args.split == "transfer" else ["single", "mute"]:
        evaluate(args, part, ear)


if __name__ == "__main__":
    main()
