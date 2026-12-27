"""Calibrate and audit a procedural neck pickup on isolated P2 strokes.

H. Pedroza, W. Abreu, R. M. Corey and I. R. Roman. Guitar-TECHS, CC BY 4.0.
https://zenodo.org/records/14963133 . FOLDER should hold P2_singlenotes.zip.
TECHNIQUES should hold P2_techniques.zip. The fit uses the same fret
partition as coil_palm_audit. Vibrato is reserved for transfer.
All synthesis parameters are scalar. Dry and driven evaluations are distinct.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import warnings
import zipfile
from pathlib import Path

import coil_palm_audit as ca
import numpy as np
from notes import SingleCoilGuitar
from notes.engine import Voice
from notes.engine.coil import OPEN
from notes.engine.nickel import MUTE, RING, TREBLE_RATES, closure, excitation, rates
from scipy.io import wavfile
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt

sr = ca.SR
sos = butter(4, 45, fs=sr, btype="highpass", output="sos")


def raw(part, d, palm):
    if part == "mute":
        x, _, slots = ca.load(palm, "P2")
        notes = ca.read_midi_performance(palm / "P2-PalmMute.mid").notes
        return x, [(j, i, f, notes[j].velocity, notes[j].offset - notes[j].onset) for j, i, f in slots]
    if part == "single":
        archive = d / "P2_singlenotes.zip"
        name = "allsinglenotes"
        positions = [(5 - j // 23, j % 23) for j in range(138)]
    else:
        archive = palm / "P2_techniques.zip"
        name = "Vibrato"
        positions = [([5, 4, 2, 1, 0][j // 22], j % 22 + 1) for j in range(110)]
    expect = "40fbf03d8b04bb2cf42df20f36dc2254" if part == "single" else ca.DIGEST["P2"]
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != expect:
            raise ValueError(f"Unexpected checksum for {archive.name}")
    with zipfile.ZipFile(archive) as z:
        p = d / (name + ".mid")
        p.write_bytes(z.read(archive.stem + "/midi/midi_" + name + ".mid"))
        notes = ca.read_midi_performance(p).notes
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            rate, x = wavfile.read(io.BytesIO(z.read(archive.stem + "/audio/directinput/directinput_" + name + ".wav")))
        if rate != sr:
            raise ValueError("Expected 48 kHz")
        if x.ndim == 2:
            if x.shape[1] != 2 or not np.array_equal(x[:, 0], x[:, 1]):
                raise ValueError("Expected dual mono")
            x = x[:, 0]
        x = x.astype(np.float32) / (2.0 ** (x.itemsize * 8 - 1)) if x.dtype.kind == "i" else x
    slots = []
    for j, (i, f) in enumerate(positions):
        match = [e for e in notes if abs(4 * j - e.onset) < 0.3 and e.pitch == OPEN[i] + f and e.channel == i]
        if match:
            n = max(match, key=lambda e: e.offset - e.onset)
            slots.append((j, i, f, n.velocity, n.offset - n.onset))
        else:
            print("exclude", j, i + 1, f)
    return x, slots


def where(x, slot, i, fret, stamp):
    # A previous string sometimes rings into the next four-second slot.
    # Use the MIDI pickup delay prior only if the energy onset is far away.
    hz = 440 * 2 ** ((OPEN[i] + fret - 69) / 12)
    estimate = max(0, round(sr * (stamp - 0.013 - 2.0 / hz)))
    start = ca.onset(x, slot)
    return int(estimate if abs(start - estimate) > 0.018 * sr else start)


def read(part, d, palm):
    raw_x, slots = raw(part, d, palm)
    x = raw_x
    x = sosfilt(sos, x)
    p = {"single": d / "allsinglenotes.mid", "mute": palm / "P2-PalmMute.mid", "vib": d / "Vibrato.mid"}[part]
    notes = ca.read_midi_performance(p).notes
    return (
        raw_x,
        x,
        [
            (
                j,
                i,
                f,
                v,
                g,
                where(
                    x,
                    j,
                    i,
                    f,
                    next(
                        n.onset
                        for n in notes
                        if abs(n.onset - 4 * j) < 0.3 and n.pitch == OPEN[i] + f and n.channel == i
                    ),
                ),
            )
            for j, i, f, v, g in slots
        ],
    )


def harmonic(y, hz, t, mute=False):
    length = max(0.018, min(0.045, 5.5 / hz)) if mute or t < 0.05 else max(0.04, min(0.1, 10.0 / hz))
    n = round(length * sr)
    start = max(0, round(t * sr - n / 2))
    a = y[start : start + n]
    w = np.hanning(n)
    z = abs(np.fft.rfft(w * a, 16384)) * 2 / w.sum()
    f = np.fft.rfftfreq(16384, 1 / sr)
    peaks = []
    for k in range(1, 13):
        width = min(0.33 * hz, hz * k * 0.042 + 6)
        lo, hi = np.searchsorted(f, [hz * k - width, hz * k + width])
        u = z[lo:hi].argmax() + lo
        peaks.append(20 * np.log10(1.0e-10 + z[u]))
    return (start + n * 0.5) / sr, peaks


def extract(part, d, palm):
    _, x, slots = read(part, d, palm)
    out = []
    for _, i, fret, vel, gate, a in slots:
        if fret not in ca.FRETS["fit"]:
            continue
        y = x[a : a + 144000]
        hz = 440 * 2 ** ((OPEN[i] + fret - 69) / 12)
        ts = (
            [0.009, 0.025, 0.042, 0.065, 0.09, 0.115, 0.14, 0.17, 0.22, 0.28, 0.36, 0.48, 0.68, 0.94]
            if part == "mute"
            else [0.01, 0.03, 0.065, 0.12, 0.19, 0.28, 0.45, 0.65, 0.90, 1.25, 1.7, 2.1, 2.5]
        )
        for t in ts:
            dt, peaks = harmonic(y, hz, t, part == "mute")
            out.append([i, fret, hz, vel, gate, dt, *peaks])
    return np.array(out)


def fit_treble(a):
    """Track resolved overtones above 1.5 kHz, keeping weak late bins separate from the main fit."""
    slopes = [[] for _ in range(3)]
    for row in a.reshape(-1, 13, a.shape[1]):
        index = int(row[0, 0])
        if index >= 3:
            continue
        times = row[:, 5]
        for harmonic in range(1, 13):
            hz = row[0, 2] * harmonic
            db = row[:, 5 + harmonic]
            use = (times >= 0.025) & (times <= 0.9) & (db > -92.0)
            if 1500 < hz <= 5100 and use.sum() >= 5:
                slope = -np.polyfit(times[use], db[use], 1)[0]
                slopes[index].append((slope - 4.0) / (hz * 0.001))
    return np.array([np.median(wire) for wire in slopes])


def free_fit(a):
    i = a[:, 0:1].astype(int)
    r = 2 ** (a[:, 1:2] / 12)
    hz = a[:, 2:3]
    t = a[:, 5:6]
    h = np.arange(1.0, 13.0)
    freq = hz * h
    amp = a[:, 6:18]
    valid = (freq <= 6000.0) & (t >= 0.025) & (t <= 1.75)
    weights = (
        np.where(t <= 0.20, 1.0, np.where(t <= 0.80, 0.84, 0.57))
        * np.where(h <= 3, 1.32, 1.0)
        * np.where(amp > -63.0, 1.0, 0.51)
    )

    def vec(base, slope, loss, extra, *pars):
        return np.r_[np.repeat(base, 6), np.repeat(slope, 6), np.broadcast_to(loss, (6,)), np.repeat(extra, 6), pars]

    init = vec(
        -28.0,
        2.0,
        [6.0, 6.0, 4.0, 3.0, 3.0, 2.0],
        1.3,
        0.215,
        0.184,
        1.0,
        0.045,
        0.055,
        7.0,
        24.0,
        6.0,
        0.6,
        1.6,
        1.5,
        2.0,
    )
    lo = vec(-49.0, -10.0, 1.0, 0.08, 0.187, 0.135, 0.72, 0.006, 0.003, 1.0, 3.0, 2.0, 0.05, 0.2, 0.6, 0.0)
    hi = vec(-14.0, 13.0, 15.0, 12.0, 0.255, 0.217, 1.2, 0.22, 0.35, 14.0, 50.0, 20.0, 2.0, 3.0, 2.9, 18.0)

    def err(p):
        mag, _ = excitation(p, i, h, r, None, None)
        rate = rates(p, i, h, r, hz, False)
        est = mag - t * rate - 10 * np.log10(1.0 + (freq / 3000.0) ** 4)
        delta = np.maximum(-77.0, est) - np.maximum(-77.0, amp)
        center = p[:24].reshape(4, 6)
        reg = np.array([2.0, 3.0, 1.0, 3.0])[:, None] * (center - center.mean(1)[:, None])
        return np.r_[(weights * delta)[valid], reg.ravel(), (p[24:27] - init[24:27]) * 85.0]

    return least_squares(err, init, bounds=(lo, hi), loss="soft_l1", f_scale=3.0, max_nfev=160).x


def mute_fit(a):
    i = a[:, 0:1].astype(int)
    r = 2 ** (a[:, 1:2] / 12)
    hz = a[:, 2:3]
    t = a[:, 5:6]
    h = np.arange(1.0, 13.0)
    freq = hz * h
    amp = a[:, 6:18]
    valid = (freq <= 5800.0) & (t <= 0.48)
    weights = (
        np.where(t <= 0.1, 1.0, np.where(t <= 0.2, 0.9, 0.57))
        * np.where(h <= 3, 1.35, 1.0)
        * np.where(amp > -62.0, 1.0, 0.55)
    )

    def vec(base, slope, loss, delay, brake, *pars):
        return np.r_[
            np.repeat(base, 6),
            np.repeat(slope, 6),
            np.repeat(loss, 6),
            np.broadcast_to(delay, (6,)),
            np.repeat(brake, 6),
            pars,
        ]

    init = vec(
        -20.0,
        -2.0,
        40.0,
        [0.1, 0.1, 0.13, 0.16, 0.18, 0.23],
        400.0,
        0.216,
        0.165,
        0.98,
        0.08,
        0.23,
        7.0,
        12.0,
        6.0,
        0.8,
        1.2,
        8.0,
        0.45,
    )
    lo = vec(-39.0, -11.0, 4.0, 0.035, 10.0, 0.192, 0.12, 0.6, 0.01, 0.03, 1.0, 1.0, 1.4, -0.3, 0.4, 0.0, -0.25)
    hi = vec(-4.0, 11.0, 200.0, 0.48, 1800.0, 0.26, 0.205, 1.24, 0.23, 0.69, 15.0, 50.0, 20.0, 2.8, 2.4, 100.0, 2.0)

    def err(p):
        mag, _ = excitation(p, i, h, r, None, None)
        loss = t * rates(p, i, h, r, hz, True) + closure(p, i, r, t)
        est = mag - loss - 10 * np.log10(1.0 + (freq / 3000.0) ** 4)
        delta = np.maximum(-69.0, est) - np.maximum(-69.0, amp)
        center = p[:30].reshape(5, 6)
        reg = np.array([2.0, 3.0, 0.12, 53.0, 0.008])[:, None] * (center - center.mean(1)[:, None])
        return np.r_[(weights * delta)[valid], reg.ravel(), (p[30:33] - init[30:33]) * 90.0]

    return least_squares(err, init, bounds=(lo, hi), loss="soft_l1", f_scale=3.0, max_nfev=160).x


def synth(model, part, i, fret, slot, seed):
    pitch = OPEN[i] + fret
    params = dict(string=i + 1, palm_mute=part == "mute")
    if part == "vib":
        # No tracking of pitch or delay from the transfer target.
        params.update(vibrato=0.115, vibrato_rate=5.5, vibrato_delay=0.2)
    v = Voice(440 * 2 ** ((pitch - 69) / 12), pitch, 1.0, 0.75, params)
    u = model.voice(v, ca.CTX, np.random.default_rng(seed + slot))
    return model.inserts()[0].process(u, ca.CTX)[:sr]


def drive(x):
    # One RMS adjustment per input into a common software pedal.
    normalized = x * (0.035 / np.sqrt(np.mean(x[:1920] ** 2)))
    return ca.CAB.process(ca.DRIVE.process(normalized, ca.CTX), ca.CTX)


def vectors(x, ear):
    return [ear.embed_audio(x[:n], sr) for n in (sr // 5, sr)]


def assess(args, part, ear):
    raw_x, x, slots = read(part, args.folder, args.techniques)
    models = {
        "old": SingleCoilGuitar(pickup="neck", amplified=False, palm_model="contact"),
        "nickel": SingleCoilGuitar.nickel_neck(amplified=False),
    }
    if part == "mute":
        models["waveguide"] = SingleCoilGuitar(pickup="neck", amplified=False)
    rows = []
    for slot, i, fret, _, _, start in slots:
        if part != "vib" and fret not in ca.FRETS[args.split]:
            continue
        pitch = OPEN[i] + fret
        hz = 440 * 2 ** ((pitch - 69) / 12)
        plain = raw_x[start : start + sr].astype(float)
        ref = x[start : start + sr]
        reference = {
            "raw": ca.features(plain, hz),
            "filtered": ca.features(ref, hz),
            "drive": ca.features(drive(ref), hz),
        }
        if ear:
            target = vectors(plain, ear)
        row = dict(slot=slot, string=i + 1, fret=fret, pitch=pitch, t=start / sr - 4 * slot)
        for tag, model in models.items():
            src = synth(model, part, i, fret, slot, args.seed)
            out = sosfilt(sos, src)
            row[tag] = {}
            for channel, signal in [("raw", src), ("filtered", out), ("drive", drive(out))]:
                pred = ca.features(signal, hz)
                metrics = ca.score(reference[channel], pred)
                metrics["trim"] = float(pred["level"] - reference[channel]["level"])
                row[tag][channel] = metrics
            if ear:
                a, b = vectors(src, ear)
                row[tag]["raw"]["mert_200"] = float(a @ target[0])
                row[tag]["raw"]["mert"] = float(b @ target[1])
        rows.append(row)
        if len(rows) % 24 == 0:
            print(part, len(rows), flush=True)
    suffix = "-mert" if ear else ""
    name = f"neck-{part}-{args.split}-{args.seed}{suffix}.json"
    (args.folder / name).write_text(json.dumps(rows, allow_nan=False))
    for channel in ("raw", "filtered", "drive"):
        keys = list(rows[0]["old"][channel])
        print(part, len(rows), channel, keys)
        for tag in models:
            print(tag, np.round([np.mean([r[tag][channel][k] for r in rows]) for k in keys], 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("techniques", type=Path)
    parser.add_argument("split", choices=(*ca.FRETS, "transfer"))
    parser.add_argument("--seed", type=int, default=551)
    parser.add_argument("--ear", type=Path)
    args = parser.parse_args()
    if args.split == "fit":
        for name, fn, expected in [("single", free_fit, RING), ("mute", mute_fit, MUTE)]:
            data = extract(name, args.folder, args.techniques)
            params = fn(data)
            np.testing.assert_allclose(params, expected, rtol=0.0, atol=0.0002)
            if name == "single":
                np.testing.assert_allclose(fit_treble(data), TREBLE_RATES, rtol=0.0, atol=0.0051)
            print("reproduced", name, len(data), flush=True)
    ear = None
    if args.ear:
        import torch
        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(args.ear, device="cpu")
    for name in ["vib"] if args.split == "transfer" else ["single", "mute"]:
        assess(args, name, ear)


if __name__ == "__main__":
    main()
