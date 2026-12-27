"""Audit generated stereo microphone pairs against separate MuldjordKit 3 channels.

Lars Muldjord, CC BY 4.0. Drum samples provided by DrumGizmo.org.
https://www.drumgizmo.org/wiki/doku.php?id=kits:muldjordkit
The room and overhead returns are incremental. The same close feed is
used for comparison with and without the stereo sends. The recorded
close channel is used solely for diagnostic measurements.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import shell_audit as sa
from notes import RockKit
from notes.engine.shell_mics import ROUTES, returns
from scipy.signal import butter, sosfilt


def channels(folder, row):
    import warnings

    from scipy.io import wavfile

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, data = wavfile.read(folder / "references" / row["filename"])
    if rate != 44100 or data.shape[1] != 16:
        raise ValueError("Invalid drum reference")
    y = data[:, [row["channel"], 5, 6, 0, 1]].T
    y = y.astype(float) / (2.0 ** (data.itemsize * 8 - 1)) if data.dtype.kind == "i" else y.astype(float)
    start = sa.onset(y[0], rate)
    return y[:, start:]


def relative(x):
    y = sosfilt(butter(2, 30.0, fs=44100, btype="highpass", output="sos"), x[:, :44100])
    n = y.shape[1] // 44 * 44
    blocks = y[:, :n].reshape(5, -1, 44)
    power = np.mean(blocks**2, axis=-1)
    start = np.argmax(power > power.max(1)[:, None] * 0.01, axis=1)
    taper = np.ones(y.shape[1])
    taper[-2205:] = np.linspace(1.0, 0.0, 2205)
    p = abs(np.fft.rfft(taper * y, n=44100)) ** 2
    bins = [25, 80, 150, 300, 800, 2300, 6000, 15000]
    freq = sa.db(np.add.reduceat(p, bins, axis=-1)[:, :-1])
    return np.c_[start[1:] - start[0], freq[1:] - freq[:1]]


def fit(folder):
    result = {}
    for group in [*sa.ctl, "KdrumL"]:
        measurements = [
            relative(channels(folder, row))
            for row in sa.catalog(folder)
            if row["role"] == "fit" and row["group"] == group
        ]
        result[sa.art[group]] = np.rint(np.median(measurements, axis=0)).astype(int)
    return result


def match(ref, pred):
    a = ref[:, :44100]
    b = pred[:, :44100]
    aa, bb = relative(a), relative(b)

    def energies(z):
        return sa.db(np.mean(z**2, 1))

    def distance(x, y):
        return float(np.mean(abs(x - y)))

    def diff(pair):
        level = energies(pair)
        corr = np.corrcoef(pair)[0, 1]
        return np.array([level[0] - level[1], corr])

    actual = np.array([diff(a[1:3]), diff(a[3:5])])
    candidate = np.array([diff(b[1:3]), diff(b[3:5])])
    return dict(
        delay_ms=distance(aa[:, 0], bb[:, 0]),
        bands_db=distance(aa[:, 1:], bb[:, 1:]),
        side_db=distance(actual[:, 0], candidate[:, 0]),
        correlation=distance(actual[:, 1], candidate[:, 1]),
    )


def pair_outputs(row, src):
    y = np.zeros(44100)
    y[: min(len(y), len(src))] = src[:44100]
    name = sa.art[row["group"]]
    overheads = returns(y, 44100, name, 1.0, 0.0)
    ambience = returns(y, 44100, name, 0.0, 1.0)
    return np.vstack([y, overheads[:, :44100], ambience[:, :44100]])


def evaluate(folder, row):
    name = row["group"]
    target = channels(folder, row)
    close = target[0]
    wave = sa.synth(name, row["velocity"], RockKit(shell_model="studio"), 451 + row["id"])
    result = dict(group=name, id=row["id"])
    for tag, source in [("measured_input", close), ("synth", wave)]:
        pred = pair_outputs(row, source)
        base = np.repeat(pred[:1], 5, axis=0)
        # Match the mean level for each of the four mono-feed controls.
        for j in range(4):
            db = float(np.mean(ROUTES[sa.art[name]][j][1:]))
            base[1 + j] *= 10 ** (db / 20.0)
        result[tag] = dict(mono=match(target, base), stereo=match(target, pred))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("split", choices=["fit", "development", "test", "transfer"])
    args = parser.parse_args()
    if args.split == "fit":
        for name, value in fit(args.folder).items():
            np.testing.assert_array_equal(value, ROUTES[name])
        print("Reproduced all routes")
        return
    rows = [evaluate(args.folder, r) for r in sa.catalog(args.folder) if r["role"] == args.split]
    for key in ["measured_input", "synth"]:
        for method in ["mono", "stereo"]:
            print(
                args.split,
                len(rows),
                key,
                method,
                {k: round(float(np.mean([r[key][method][k] for r in rows])), 3) for k in rows[0][key][method]},
            )
    (args.folder / f"pairs-{args.split}.json").write_text(json.dumps(rows, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
