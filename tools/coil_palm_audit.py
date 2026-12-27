"""Audit isolated muted strings in the two Guitar-TECHS technique archives.

H. Pedroza, W. Abreu, R. M. Corey and I. R. Roman. CC BY 4.0.
https://zenodo.org/records/14963133 . Only PalmMute and its MIDI are read.
Place P1_techniques.zip and P2_techniques.zip in FOLDER. Use fit, development,
test, external. The player, string and fret splits are fixed. The software
pedal comparison processes both signals with the same chain. The microphone
comparison uses the P1 cabinet and the actual amplifier microphone track.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
from notes import Cabinet, PedalDrive, SingleCoilGuitar
from notes.engine import RenderContext, Voice
from notes.engine.coil import OPEN
from notes.engine.coil_palm import COEFFICIENTS, FRICTION, palm_modes
from notes.performance import read_midi_performance
from scipy.io import wavfile
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt

SR = 48000
CTX = RenderContext(SR, 106)
DIGEST = {"P1": "18634a41a6db5a8de10d07eb3122a872", "P2": "f4189251ce50be25f06a173b2c2bba00"}
FRETS = {
    "fit": (0, 2, 5, 7, 9, 10, 12, 15, 17, 20),
    "development": (3, 8, 14, 19),
    "test": (1, 4, 6, 11, 13, 16, 18, 21, 22),
}
NAMES = ("waveguide", "score", "tuned", "contact")
CHANNELS = ("di", "mic", "pedal")
CAB = Cabinet(model="combo", room=0.0)
DRIVE = PedalDrive.rodent(0.71, 0.72)


def load(folder, tag):
    path = folder / f"{tag}_techniques.zip"
    with path.open("rb") as raw:
        if hashlib.file_digest(raw, "md5").hexdigest() != DIGEST[tag]:
            raise ValueError(f"Unexpected archive {path.name}")
    with zipfile.ZipFile(path) as a:
        midi = folder / (tag + "-PalmMute.mid")
        midi.write_bytes(a.read(f"{tag}_techniques/midi/midi_PalmMute.mid"))
        notes = read_midi_performance(midi).notes
        dry = audio(a, tag, "directinput")
        wet = audio(a, tag, "micamp") if tag == "P1" else None
    slots = []
    if tag == "P1":
        # The release has only one MIDI channel here and some retriggers.
        for slot in range(138):
            i, fret = 5 - slot // 23, slot % 23
            if not any(abs(e.onset - 4 * slot) < 0.6 and e.pitch == OPEN[i] + fret for e in notes):
                raise ValueError("Missing P1 MIDI annotation")
            slots.append((slot, i, fret))
    else:
        # P2 omits four open strings. Drop a repeated fret 15 in the
        # ascending high-e scale where the expected fret is 14.
        if len(notes) != 134:
            raise ValueError("Unexpected P2 take")
        for slot, e in enumerate(notes):
            i = e.channel
            expected = slot if i == 5 else slot - 111 if i == 0 else slot - 22 * (5 - i)
            if abs(e.onset - 4 * slot) > 0.12:
                raise ValueError("Invalid P2 grid")
            if e.pitch - OPEN[i] != expected:
                print("Excluded inconsistent label", slot, i + 1, expected, e.pitch - OPEN[i])
                continue
            slots.append((slot, i, expected))
    return dry, wet, slots


def audio(archive, tag, source):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        sr, x = wavfile.read(io.BytesIO(archive.read(f"{tag}_techniques/audio/{source}/{source}_PalmMute.wav")))
    # P2 PalmMute DI stores the same mono channel twice. Do not silently
    # collapse a different stereo recording or assume a channel ordering.
    if x.ndim == 2 and x.shape[1] == 2 and np.array_equal(x[:, 0], x[:, 1]):
        x = x[:, 0]
    if sr != SR or x.ndim != 1:
        raise ValueError("Unexpected audio format")
    if x.dtype.kind == "i":
        return (x / 2 ** (x.itemsize * 8 - 1)).astype("f")
    return x


def onset(x, i):
    j = round(max(0, (4 * i - 0.25) * SR))
    y = x[j : j + round(0.8 * SR)]
    a = np.mean(y.reshape(-1, 48) ** 2, axis=1)
    ix = np.where(a > 0.022 * a.max())[0][0]
    return j + 48 * ix


def harmonic(x, freq, t):
    length = max(0.012, min(0.038, 3.8 / freq))
    n = round(length * SR)
    start = max(0, round(t * SR - n / 2))
    a = x[start : start + n]
    w = np.hanning(n)
    nfft = 8192
    A = abs(np.fft.rfft(a * w, nfft))
    lo, hi = np.round(freq * nfft / SR * np.array([0.88, 1.15])).astype(int)
    k = A[lo:hi].argmax() + lo
    d1, d2, d3 = np.log(1.0e-12 + A[k - 1 : k + 2])
    shift = k + np.clip(0.5 * (d1 - d3) / min(-1.0e-12, d1 + d3 - 2 * d2), -0.5, 0.5)
    f = shift * SR / nfft
    hz = f if 0.95 * freq < f < 1.05 * freq else freq
    basis = np.exp(2j * np.pi * hz * np.arange(n) / SR)
    fit = (np.array([basis**h for h in range(1, 11)]) @ (w * a)) * 2 / w.sum()
    return (start + n * 0.5) / SR, 20 * np.log10(abs(fit) + 1.0e-10)


def measurements(x):
    x = sosfilt(butter(2, 50.0, fs=SR, btype="highpass", output="sos"), x)
    features = []
    for i, p in enumerate(OPEN):
        for fret in FRETS["fit"]:
            t = onset(x, (5 - i) * 23 + fret)
            freq = 440 * 2 ** ((p + fret - 69) / 12)
            for dt in [0.006, 0.015, 0.025, 0.04, 0.06, 0.085, 0.12, 0.17, 0.24, 0.34, 0.48, 0.68, 0.95]:
                timing, amp = harmonic(x[t : t + SR * 2], freq, dt)
                features.append([i, fret, freq, timing, *amp])
    return np.array(features)


def fit(a):
    i = a[:, 0].astype(int)[:, None]
    r = 2 ** (a[:, 1:2] / 12)
    h = np.arange(1, 11, dtype=float)[None, :]
    freq = a[:, 2:3] * h
    t = a[:, 3:4]
    actual = a[:, 4:]
    valid = (freq < 5300.0) & (t <= 0.68)
    w = np.where(actual > -55.0, 1.0, 0.57) * np.where(h == 1.0, 1.4, 1.0) * np.where(t <= 0.085, 1.0, 0.79)

    def vec(b, s, rate, k, tilt, cut, *other):
        return np.r_[
            np.repeat(b, 6),
            np.repeat(s, 6),
            np.broadcast_to(rate, (6,)),
            np.repeat(k, 6),
            np.repeat(tilt, 6),
            np.repeat(cut, 6),
            other,
        ]

    init = vec(
        -34.0, 8.0, [110.0, 120.0, 55.0, 60.0, 34.0, 12.0], 1.7, 8.0, 4.0, 0.14, 0.055, 0.025, 1.56, 1300.0, 17.0
    )
    lo = vec(-48.0, 0.0, 4.0, 0.6, 2.0, 1.2, 0.085, 0.025, 0.008, 1.0, 600.0, 5.0)
    hi = vec(-22.0, 18.0, 340.0, 4.0, 14.0, 14.0, 0.24, 0.095, 0.07, 2.4, 6000.0, 38.0)

    def err(p):
        amp, loss = palm_modes(p, i, h, r)
        estimate = amp - t * loss - 10 * np.log10(1 + (freq / 4000.0) ** 4)
        diff = np.maximum(estimate, -67.0) - np.maximum(actual, -67.0)
        z = p[:36].reshape(6, 6)
        return np.r_[
            (diff * w)[valid],
            ((z - z.mean(1)[:, None]) * np.array([2.0, 2.0, 0.0, 6.0, 3.0, 1.5])[:, None]).ravel(),
            (p[36:39] - init[36:39]) * 90.0,
        ]

    sol = least_squares(err, init, bounds=(lo, hi), loss="soft_l1", f_scale=3.0, max_nfev=170)
    return sol.x


def db(q):
    return 10 * np.log10(np.maximum(1.0e-16, q))


def features(sig, hz):
    # First 40 ms set a common scale for all subsequent windows.
    bounds = (0, 0.012, 0.04, 0.08, 0.16, 0.32, 0.56, 0.86)
    ref = db(np.mean(sig[:1920] ** 2))
    levels = []
    shapes = []
    high = []
    for a, b in zip(bounds, bounds[1:], strict=False):
        frame = sig[round(a * SR) : round(b * SR)]
        n = 16384
        p = abs(np.fft.rfft(frame * np.hanning(len(frame)), n)) ** 2
        f = np.fft.rfftfreq(n, 1 / SR)
        bins = np.searchsorted(f, np.geomspace(65.0, 8000.0, 22))
        parts = np.add.reduceat(p, bins)[:-1]
        level = db(np.mean(frame**2)) - ref
        levels.append(max(-48.0, level))
        fraction = parts / max(1.0e-16, p.sum())
        shapes.append(np.maximum(-54.0, db(fraction) + level))
        high.append(max(-52.0, db(p[(f >= 2300.0) & (f < 6000.0)].sum() / max(1.0e-16, p.sum()))))
    # A gate long enough to resolve low fundamentals without including the next stroke.
    frame = sig[:5760]
    p = abs(np.fft.rfft(frame * np.hanning(len(frame)), 16384)) ** 2
    partials = [p[abs(f - h * hz) < max(16.0, h * hz * 0.036)].sum() for h in range(1, 7)]
    harmonics = np.maximum(-45.0, db(np.array(partials) / max(1.0e-16, p.sum())))
    return dict(
        shape=np.array(shapes),
        onset=shapes[0],
        level=ref,
        decay=np.array(levels[2:]),
        early=np.array(levels[:2]),
        edge=np.array(high[:3]),
        harmonics=harmonics,
    )


def score(a, b):
    return {k: float(np.mean(abs(a[k] - b[k]))) for k in a}


def median_decay(dry, slots):
    def fit_one(start):
        edges = np.arange(0, 12) * round(0.04 * SR)
        val = np.array([db(np.mean(dry[start + a : start + b] ** 2)) for a, b in zip(edges, edges[1:], strict=False)])
        # Robust single loss baseline. Ignore the final noise floor.
        sel = val > val[0] - 35
        if sum(sel) < 2:
            return 0.08
        rate = -np.polyfit(np.arange(11)[sel] * 0.04, val[sel], 1)[0]
        return 60.0 / max(10.0, rate)

    return float(np.median([fit_one(onset(dry, k)) for k, _, fret in slots if fret in FRETS["fit"]]))


def synth(tag, i, pitch, model, decay, seed):
    options = dict(palm_model="contact" if model == "contact" else "waveguide", amplified=False)
    g = SingleCoilGuitar.flatwound(**options) if tag == "P1" else SingleCoilGuitar(pickup="neck", **options)
    params = {"string": i + 1, "palm_mute": True}
    if model == "score":
        params.update(mute_decay=1.09, mute_rise=0.009, pick_hardness=0.54)
    if model == "tuned":
        params.update(mute_decay=decay)
    freq = 440 * 2 ** ((pitch - 69) / 12)
    voice = Voice(freq, pitch, 1.0, 0.75, params)
    x = g.voice(voice, CTX, np.random.default_rng(seed))[:SR]
    return g.inserts()[0].process(x, CTX)


def signal_paths(x, y, tag):
    if tag == "P2":
        return {"di": x}
    # Reference and synth at identical early RMS into the nonlinear stage.
    controlled = x * (0.035 / np.sqrt(np.mean(x[:1920] ** 2)))
    return {
        "di": x,
        "mic": CAB.process(x, CTX) if y is None else y,
        "pedal": CAB.process(DRIVE.process(controlled, CTX), CTX),
    }


def evaluate(tag, dry, wet, slots, decay, seed, ear=None):
    rows = []
    for slot, i, fret in slots:
        pitch = OPEN[i] + fret
        freq = 440 * 2 ** ((pitch - 69) / 12)
        start = onset(dry, slot)
        offset = onset(wet, slot) if wet is not None else start
        ref = signal_paths(dry[start : start + SR], None if wet is None else wet[offset : offset + SR], tag)
        vectors = {name: features(x, freq) for name, x in ref.items()}
        row = dict(
            slot=slot, string=i + 1, fret=fret, pitch=pitch, di_offset=start / SR - slot * 4, lag=(offset - start) / SR
        )
        reference = {k: ear.embed_audio(x, SR) for k, x in ref.items()} if ear else {}
        for name in NAMES:
            x = synth(tag, i, pitch, name, decay, seed + slot)
            row[name] = {}
            for channel, y in signal_paths(x, None, tag).items():
                candidate = features(y, freq)
                metrics = score(vectors[channel], candidate)
                metrics["gain"] = float(candidate["level"] - vectors[channel]["level"])
                if ear:
                    metrics["mert"] = float(reference[channel] @ ear.embed_audio(y, SR))
                row[name][channel] = metrics
        rows.append(row)
        if len(rows) % 24 == 0:
            print(len(rows), flush=True)
    return rows


def fit_pick(x, slots):
    """Estimate a friction spectrum from the residual energy in the first two windows."""
    from notes.engine.coil_palm import palm_voice
    from notes.engine.dsp import biquad

    f = np.fft.rfftfreq(2048, 1 / 48000)[:344]
    bins = np.searchsorted(f, np.geomspace(65.0, 8000.0, 22))

    def powers(y):
        v = []
        for a, b in [(0, 576), (576, 1920)]:
            w = np.hanning(b - a)
            v.append(abs(np.fft.rfft(y[a:b] * w, 2048)[: len(f)]) ** 2 * 2 / 2048 / (w @ w))
        return np.array(v)

    def transfer(kind, fc, q):
        b, a = biquad(kind, fc, 48000, q)
        z = np.exp(-2j * np.pi * f / 48000)
        return abs((b[0] + b[1] * z + b[2] * z * z) / (1 + a[1] * z + a[2] * z * z)) ** 2

    def fold(p, norm):
        q = np.add.reduceat(p, bins, axis=-1)[..., :-1]
        return np.maximum(-54, db(q / norm[:, None, None]))

    def shape(k, real, synth, r):
        nrm = real.sum(-1) @ np.array([0.3, 0.7])
        target = fold(real, nrm)
        init = np.array([4100.0 - k * 320.0, -33.0, 500.0, 2400.0 - k * 200.0, 5.0])
        pickup = transfer("lowpass", 4000.0, 0.7)

        def err(p):
            cut, lv, bass, fc, tau = p
            filt = transfer("highpass", bass, 0.71) * transfer("lowpass", fc, 0.707) ** 2 * pickup
            env = np.exp(-2 * np.arange(1920) / 48 / tau)
            mean = [np.average(env[a:b], weights=np.hanning(b - a) ** 2) for a, b in [(0, 576), (576, 1920)]]
            hiss = filt * 2.0 / 2048 * 10 ** (lv / 10.0) * np.array(mean)[:, None]
            pred = synth / (1 + (f / cut) ** 8) + hiss * r[:, None, None] ** 0.5
            obj = fold(pred, pred.sum(-1) @ np.array([0.3, 0.7])) - target
            prior = (p - init) * np.array([0.004, 0.32, 0.003, 0.003, 1.3])
            return np.r_[(obj * np.array([1.0, 0.57])[:, None]).ravel(), prior]

        sol = least_squares(
            err, init, bounds=([1150, -55, 60, 650, 2.1], [6400, -17, 2200, 4300, 9.0]), loss="soft_l1", f_scale=3.0
        )
        print(k, np.round(sol.x, 3), np.mean(abs(err(sol.x))), flush=True)
        return sol.x

    result = []
    for i in range(6):
        seen = []
        g = SingleCoilGuitar.flatwound(palm_model="contact", pick_noise=0.0, amplified=False)
        for slot, k, fret in slots:
            if i != k or fret not in FRETS["fit"]:
                continue
            a = onset(x, slot)
            hz = 440 * 2 ** ((OPEN[i] + fret - 69) / 12)
            v = Voice(hz, OPEN[i] + fret, 0.05, 0.75, {"string": i + 1, "palm_mute": True})
            raw = palm_voice(
                g,
                v,
                CTX,
                np.random.default_rng(173 + slot),
                i,
                2 ** (-fret / 12),
                None,
                0.7,
                1.0,
                friction=(np.inf, 0.0, 0.0, 0.0, 0.0),
            )
            pred = g.inserts()[0].process(raw, CTX)
            seen.append((powers(x[a : a + 1920]), powers(pred), 2 ** (fret / 12)))
        result.append(shape(i, *[np.array(t) for t in zip(*seen, strict=True)]))

    return np.array(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("split", choices=(*FRETS, "external"))
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--ear", type=Path)
    args = parser.parse_args()
    folder = args.folder
    split = args.split
    tag = "P2" if split == "external" else "P1"
    dry, wet, slots = load(folder, tag)
    if split == "fit":
        params = fit(measurements(dry))
        np.testing.assert_allclose(params, COEFFICIENTS, rtol=0.0, atol=0.0002)
        fitted = fit_pick(dry, slots)
        for column, tolerance in enumerate((0.55, 0.055, 0.55, 0.55, 0.0055)):
            np.testing.assert_allclose(fitted[:, column], np.array(FRICTION)[:, column], rtol=0.0, atol=tolerance)
        print("Reproduced palm coefficients", flush=True)
        decay = median_decay(dry, slots)
        (folder / "decay.json").write_text(json.dumps(decay))
    else:
        decay = json.loads((folder / "decay.json").read_text())
    if tag == "P1":
        slots = [r for r in slots if r[2] in FRETS[split]]
    print(split, len(slots), "waveguide T60", decay, flush=True)
    ear = None
    if args.ear:
        import torch
        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(args.ear, device="cpu")
    rows = evaluate(tag, dry, wet, slots, decay, args.seed, ear)
    suffix = "-mert" if ear else ""
    name = f"palm-{split}-{args.seed}{suffix}.json"
    (folder / name).write_text(json.dumps(rows, allow_nan=False))
    for channel in rows[0][NAMES[0]]:
        keys = list(rows[0][NAMES[0]][channel])
        print(channel, keys)
        for key in NAMES:
            print(key, np.round([np.mean([r[key][channel][k] for r in rows]) for k in keys], 3))


if __name__ == "__main__":
    main()
