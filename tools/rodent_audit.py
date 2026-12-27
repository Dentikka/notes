"""Calibrate and check a parametric distortion on isolated fretboard plucks.

Source: Marco Comunità, ToneTwist AFx, CC BY-NC 4.0, IDMT-GTR2 only.
https://zenodo.org/records/10455730 and https://zenodo.org/records/10796378
The local WAVs are analysis inputs only. No signal is exported. Train on
36 plucks from the first pass, leave the central setting and the complete
second pass out. Compare the integrated 4x renderer to recorded hardware.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from notes import PedalDrive
from notes.engine import RenderContext
from notes.engine.effects.pedal import _PARAMETERS, _pole
from scipy.io import wavfile
from scipy.optimize import least_squares
from scipy.signal import butter, find_peaks, sosfilt

SR = 48000
CTX = RenderContext(sr=SR, bpm=100.0)
SETTINGS = {"D030": (0.3, 0.5), "D100": (1.0, 0.5), "F000": (0.5, 0.0), "F100": (0.5, 1.0), "D050": (0.5, 0.5)}
FIT = np.isin(np.arange(126) % 21, [0, 4, 8, 12, 16, 20])
FIELDS = ("shape_db", "edge_db", "edge_bias_db", "level_db", "residual_db", "modulation_db")
HASHES = {
    "clean": "3615589b6663880ada848c1beb767e0d3f2b29fd4ea13dec2de32f06ae395897",
    "D030": "56b92d3d696b2b8aec330b83b1d9a6f1db1b44619385d2c0486798d3e279f9ac",
    "D050": "82dc3a7bcb82fe7d717dabaeceb85532483d1297ca3444e2aad2fbac542e0aa4",
    "D100": "da0896b09af129736129beee744c40169fa8491639d1d20854d68248526a2911",
    "F000": "b99f330474e5c3eddb293ec3ed3d37d545828373e7511b27d948a9e43b36092f",
    "F100": "e35cf695613988b07d494c2756556a860669175581f4700df3a5a9944aef1454",
}


def audio(folder, key):
    path = folder / (key + ".wav")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != HASHES[key]:
            raise ValueError(f"wrong ToneTwist input {key}")
    sr, x = wavfile.read(path)
    if sr != SR or x.shape != (443 * SR,) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"bad audio format in {key}")
    return x


def positions(x):
    """Fixed timing from the clean channel. Verify both chromatic passes."""
    y = x.astype(float).reshape(-1, 240)
    active = logmag(np.sqrt(np.mean(y * y, axis=-1))) > -42.0
    changes = np.diff(np.r_[False, active, False].astype(int))
    regions = []
    for left, right in np.flatnonzero(changes).reshape(-1, 2):
        if regions and left - regions[-1][1] <= 21:
            regions[-1][1] = right
        else:
            regions.append([left, right])
    passes = []
    for start, stop in [(1.8, 135.0), (218.9, 344.0)]:
        at = [i * 240 for i, j in regions if j - i > 35 and start * 200 < i < stop * 200]
        if len(at) != 126 or min(np.diff(at)) < 0.55 * SR:
            raise ValueError("expected a complete, isolated pass")
        for k, pos in enumerate(at):
            segment = x[pos + 2400 : pos + 22000]
            p = logmag(np.fft.rfft(segment * np.hanning(len(segment)), SR) / (len(segment) / 4))
            peaks = find_peaks(p[:3500], prominence=7, distance=14)[0]
            supported = peaks[(peaks >= 70) & (p[peaks] > p[70:].max() - 20)]
            pitch = (40, 45, 50, 55, 59, 64)[k // 21] + k % 21
            if not len(supported) or abs(69 + 12 * np.log2(supported[0] / 440.0) - pitch) >= 0.5:
                raise ValueError("unconfirmed string or fret")
        passes.append(at)
    return np.array(passes)


def windows(x, offsets):
    return x[offsets[:, None] + np.arange(-1920, 23520)].astype(float)


def vector(pedal):
    return np.array([getattr(pedal, key) for key in _PARAMETERS])


def solve(x, y, key, mode, mid=None):
    """Fit bounded parameters on 64 ms excerpts with 43 ms of warmup.
    Use the original-rate clipper only for the least-squares approximation.
    The actual audit always uses the same full effect as music playback.
    """

    # Alternate calibration windows in the attack and the body.
    starts = [2430, 5300, 8200, 11200, 14900, 18300]
    offsets = np.array([starts[(i + i // 6) % 6] for i in range(len(x))])
    ix = offsets[:, None] + np.arange(-2048, 3072)
    a = np.take_along_axis(x, ix, axis=1)
    b = np.take_along_axis(y, ix, axis=1)[:, 2048:]
    n = b.shape[1]
    f = np.fft.rfftfreq(n, 1 / 48000.0)
    win = np.hanning(n)
    bins = np.searchsorted(f, np.geomspace(80.0, 12000.0, 19))

    def descriptor(x):
        power = abs(np.fft.rfft(x * win)) ** 2
        total = power.sum(1, keepdims=True)
        bands = np.add.reduceat(power, bins, axis=1)[:, :-1]
        shape = 10 * np.log10(1.0e-5 + bands / total)
        edge = 10 * np.log10(1.0e-7 + power[:, (f >= 2500.0) & (f < 6000.0)].sum(1, keepdims=True) / total)
        level = 10 * np.log10(total / n**2)
        return np.hstack([shape, edge * 2.0, level * 4.0])

    target = descriptor(b)

    if mode == "tone":
        initial = [0.0, 2100.0, 10500.0, -17.0] if key == "F000" else [-3.0, 1400.0, 1050.0, -17.0]
        lower = [-19.0, 120.0, 150.0, -32.0]
        upper = [8.0, 9000.0, 21000.0, -9.0]
    elif mode == "level":
        initial = [52.0, -13.0]
        lower = [20.0, -32.0]
        upper = [84.0, 0.0]
    else:
        initial = [54.0 + 3.0 * (key == "D100"), 440.0, -8.0, 9200.0, -0.2, 0.99, 0.1, -1.0, 250.0, 3000.0, -16.0]
        lower = [30.0, 150.0, -32.0, 800.0, -0.95, 0.70, 0.0, -16.0, 40.0, 1100.0, -26.0]
        upper = [82.0, 5000.0, 0.0, 21000.0, 0.95, 1.0, 2.0, 8.0, 5500.0, 15000.0, -6.0]

    base = vector(PedalDrive.preset("distortion"))

    def expand(p):
        if mode == "level":
            return np.r_[p[0], base[1:10], p[1]]
        if mode == "tone":
            return np.r_[mid[:7], p]
        return p

    def residual(p):
        gain, low, db, high, bias, amount, dry, tilt, tc, cut, volume = expand(p)
        direct = a - _pole(a, SR, 22.0)
        u = direct + (10 ** (db / 20.0) - 1.0) * _pole(direct, SR, low)
        z = _pole(u, SR, high) * 10 ** (gain / 20.0) + bias
        v = amount * (np.tanh(z) - np.tanh(bias)) + (1.0 - amount) * (np.arcsinh(z) - np.arcsinh(bias))
        y = v + dry * direct
        y -= _pole(y, SR, 28.0)
        y += (10 ** (tilt / 20.0) - 1.0) * (y - _pole(y, SR, tc))
        signal = 10 ** (volume / 20.0) * _pole(y, SR, cut)[:, 2048:]
        e = signal - b
        return np.hstack([e[:, ::32] * 42.0, descriptor(signal) - target]).ravel()

    res = least_squares(
        residual,
        initial,
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=50 if mode == "tone" else 55,
        loss="soft_l1",
        f_scale=3.0,
    )
    return res.x


def calibrate(folder, x, offsets):
    data = {}
    for key in ("D030", "D100", "F000", "F100"):
        y = windows(audio(folder, key), offsets[FIT])
        control = solve(x[FIT], y, key, "level")
        if key.startswith("D"):
            params = solve(x[FIT], y, key, "drive")
        else:
            left, right = (np.array(data[name]["model"]) for name in ("D030", "D100"))
            mid = interpolate(left, right, np.log(0.5 / 0.3) / np.log(1 / 0.3))
            params = solve(x[FIT], y, key, "tone", mid)
        data[key] = dict(model=params.tolist(), control=control.tolist())
        print(key, params, control, flush=True)
    t = np.log(0.5 / 0.3) / np.log(1 / 0.3)
    data["D050"] = dict(
        control=((1.0 - t) * np.array(data["D030"]["control"]) + t * np.array(data["D100"]["control"])).tolist()
    )
    (folder / "parameters.json").write_text(json.dumps(data, indent=2))


def interpolate(a, b, weight):
    values = a + (b - a) * weight
    for i in [1, 3, 8, 9]:
        values[i] = np.exp(np.log(a[i]) + weight * np.log(b[i] / a[i]))
    return values


def logmag(a):
    return 20.0 * np.log10(np.maximum(abs(a), 1.0e-10))


def descriptors(x):
    # 3 stable timing windows; no onset alignment with the output.
    n = 4096
    f = np.fft.rfftfreq(n, 1 / 48000.0)
    bands = np.geomspace(80.0, 12000.0, 25)
    result = []
    for start in [2048, 8192, 16640]:
        y = x[:, start : start + 8192]
        frames = np.lib.stride_tricks.sliding_window_view(y, n, axis=1)[:, ::2048, :]
        p = np.mean(abs(np.fft.rfft(frames * np.hanning(n), axis=-1)) ** 2, axis=1)
        b = np.add.reduceat(p, np.searchsorted(f, bands), axis=1)[:, :-1]
        total = b.sum(axis=-1, keepdims=True)
        shape = np.maximum(-50.0, 0.5 * logmag(b / total))
        edge = 0.5 * logmag(p[:, (f >= 2500.0) & (f < 6000.0)].sum(axis=-1, keepdims=True) / total)
        energy = 0.5 * logmag(np.mean(y * y, axis=-1, keepdims=True))
        result.append(np.concatenate([shape, edge, energy], axis=1))
    return np.stack(result, axis=1)


def modulation(x):
    y = sosfilt(butter(3, [2500.0, 6000.0], fs=48000, btype="bandpass", output="sos"), x, axis=-1)
    env = np.sqrt((y[:, 4800:23040].reshape(len(x), -1, 48) ** 2).mean(-1))
    spectrum = abs(np.fft.rfft((env - env.mean(-1, keepdims=True)) * np.hanning(env.shape[-1]))) ** 2
    hz = np.fft.rfftfreq(env.shape[-1], 0.001)
    mod = spectrum[:, (hz >= 20.0) & (hz <= 160.0)].sum(-1)
    return 0.5 * logmag(mod / (env.mean(-1) * env.shape[-1]) ** 2)


def compare(y, ref):
    a = descriptors(y)
    b = descriptors(ref)
    start = slice(2048, 24000)
    residual = 0.5 * logmag(np.mean((y[:, start] - ref[:, start]) ** 2, 1) / np.mean(ref[:, start] ** 2, 1))
    return np.column_stack(
        [
            abs(a[:, :, :24] - b[:, :, :24]).mean((1, 2)),
            abs(a[:, :, 24] - b[:, :, 24]).mean(1),
            (a[:, :, 24] - b[:, :, 24]).mean(1),
            abs(a[:, :, 25] - b[:, :, 25]).mean(1),
            residual,
            abs(modulation(y) - modulation(ref)),
        ]
    )


def evaluate(folder, x, offsets):
    params = json.loads((folder / "parameters.json").read_text())
    output = {}
    for key, (drive, tone) in SETTINGS.items():
        y = windows(audio(folder, key), offsets)
        base = PedalDrive.preset("distortion")
        gain, trim = params[key]["control"]
        control = replace(base, gain_db=gain, trim_db=trim)
        out = {}
        for name, ped in [("base", base), ("level", control), ("model", PedalDrive.rodent(drive, tone))]:
            predictions = np.concatenate([ped.process(part, CTX) for part in np.array_split(x, 14)])
            out[name] = compare(predictions, y)
        print(key, {k: v.mean(0).round(3).tolist() for k, v in out.items()}, flush=True)
        output[key] = {k: v.tolist() for k, v in out.items()}
    (folder / "held-out.json").write_text(json.dumps(dict(metrics=FIELDS, results=output), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("task", choices=("fit", "test"))
    args = parser.parse_args()
    x = audio(args.folder, "clean")
    first, second = positions(x)
    if args.task == "fit":
        calibrate(args.folder, windows(x, first), first)
    else:
        evaluate(args.folder, windows(x, second), second)


if __name__ == "__main__":
    main()
