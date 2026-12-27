"""Paired isolated violin intervals and non-audio cello bow motion audit.

TU-Note violin, DPA, only the TwoNote subset (CC BY-ND 4.0).
https://doi.org/10.14279/depositonce-6747
Cello marker coordinates, M. Pàmies-Vilà, CC BY 4.0.
https://zenodo.org/records/10696680
Reports only derived measurements. The cello data are used for durations
of bow movements, not to infer acoustic levels or a score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes import Note, Song, Track, Violin, parse_pitch
from notes.ears import bow_pause
from notes.engine import render_score
from notes.engine.bow_phrase import soften_changes
from notes.engine.bow_turn import speed_fraction
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, savgol_filter, sosfilt

SR = 24000


def dot(a, b):
    return (a * b).sum(-1)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def motion(folder):
    """Estimate speed along the hair relative to the string at closest approach."""
    path = folder / "DataMocap_Player.csv"
    if hashlib.md5(path.read_bytes()).hexdigest() != "7cc2513edfc033108700a3fab3f35dce":
        raise ValueError("unexpected motion capture")
    m = np.loadtxt(path, delimiter=",", skiprows=1)
    if not np.allclose(np.diff(m[:, 0]), 1 / 240) or not np.isfinite(m).all():
        raise ValueError("invalid motion capture")
    tip, frog, _, _, _, nut, bridge = m[:, 1:].reshape(-1, 7, 3).transpose(1, 0, 2)
    u = unit(tip - frog)
    v = unit(nut - bridge)
    q = dot(u, v)
    s = (dot(bridge - frog, u) - q * dot(bridge - frog, v)) / (1 - q * q)
    contact = frog + s[:, None] * u
    bs = dot(contact - bridge, v)
    gap = np.linalg.norm(contact - bridge - bs[:, None] * v, axis=1)
    vel = savgol_filter(s, 11, 3, deriv=1, delta=1 / 240)
    cross = np.flatnonzero(vel[:-1] * vel[1:] <= 0)
    out = []
    for k in cross:
        if k < 60 or k > len(vel) - 62 or np.max(gap[k - 24 : k + 25]) > 0.045 or abs(q[k]) > 0.15:
            continue
        if np.min(abs(cross[cross != k] - k)) < 34:
            continue
        turn = k + abs(vel[k]) / (abs(vel[k]) + abs(vel[k + 1]))
        left, right = [np.interp(turn + sign * np.arange(0, 37), np.arange(len(vel)), vel) for sign in (-1, 1)]
        p1, p2 = (np.median(part[20:35]) for part in (left, right))
        if p1 * p2 >= 0 or min(abs(p1), abs(p2)) < 0.09:
            continue
        out.append([left / p1, right / p2])
    profiles = np.array(out)
    grid = np.arange(28) / 240.0
    # This was an exploratory fit; both halves were inspected.
    model = np.array([speed_fraction(grid / 0.115, braking) for braking in [True, False]])
    measured = profiles[:, :, : len(grid)]
    errors = {
        name: float(np.mean(abs(measured - pred)))
        for name, pred in [
            ("instant", np.ones_like(model)),
            ("symmetric", np.minimum(1.0, grid / 0.115)),
            ("curved", model),
        ]
    }
    widths = {}
    for threshold in (0.2, 0.5, 0.8):
        elapsed = np.argmax(profiles >= threshold, axis=2) * 1000.0 / 240
        widths[str(threshold)] = {
            "observed": np.median(elapsed, axis=0).tolist(),
            "model": (np.argmax(model >= threshold, axis=1) * 1000.0 / 240).tolist(),
        }
    return dict(count=len(out), mae=errors, ms=widths)


def example(folder, row):
    path = folder / "violin" / f"TwoNote_DPA_{row['id']:02d}"
    times = [float(line.split()[0]) for line in path.with_suffix(".txt").read_text().splitlines()]
    sr, x = wavfile.read(path.with_suffix(".wav"))
    assert sr == 96000 and x.ndim == 1 and x.dtype.kind == "i"
    x = resample_poly(x.astype(float) / 2 ** (8 * x.dtype.itemsize - 1), 1, 4)
    return x, times[3], times[4]


def db(x):
    return 10 * np.log10(np.maximum(1e-14, x))


def envelope(wave):
    n = len(wave) // 24
    power = (wave[: n * 24].reshape(-1, 24) ** 2).mean(axis=-1)
    return db(np.convolve(power, np.ones(20) / 20.0, mode="same"))


def edges(x, a, b):
    level = envelope(x)
    high = envelope(sosfilt(butter(3, 3000.0, fs=SR, btype="highpass", output="sos"), x))
    start = round(a * 1000)
    end = round(b * 1000)
    before = np.median(level[start - 230 : start - 40])
    after = np.median(level[end + 40 : end + 230])
    avg = (before + after) / 2
    seg = level[start - 35 : end + 35]
    j = np.argmin(seg) + start - 35

    def width(tol):
        low = j
        while low > start - 80 and level[low] < before - tol:
            low -= 1
        top = j
        while top < end + 80 and level[top] < after - tol:
            top += 1
        return low, top

    lo, hi = width(3.0)
    l2, h2 = width(10.0)
    return np.array(
        [
            start,
            end,
            before,
            after,
            avg - level[j],
            hi - lo,
            h2 - l2,
            j - lo,
            hi - j,
            j,
            high[j] - level[j],
            np.median(high[start - 220 : start - 40] - level[start - 220 : start - 40]),
        ]
    )


def example_synth(row, mode, pause=0.):
    first, second = [parse_pitch(row[key]) for key in ("first", "second")]
    level = 0.55 if row["dyn"] == "mp" else 0.90
    duration = 1.7 if mode in ("pause", "long") else .78
    a, b = Note(first, duration, level), Note(second, duration, level)
    phrase = a + b
    if mode == "finger":
        phrase = phrase.slur(transition=0.010, dip_db=5.5)
    elif mode == "turn":
        phrase = phrase.rebow()
    elif mode in ("dynamic", "pause", "long", "matched"):
        width = 0.094 if row["dyn"] == "mp" else 0.062
        if row["semitones"] == 0 and row["art"] == "detached":
            width = 0.21
        if mode == "matched":
            phrase = phrase.slur(transition=.010)
        else:
            phrase = phrase.rebow(brake=width * 0.90, recovery=width * 1.10, residual_db=-14.0,
                                  pause=pause if mode == "pause" else 0.)
    elif mode == "envelope":
        phrase = phrase.slur(transition=0.010)
    elif mode != "separate":
        raise ValueError(mode)
    instrument = Violin(vibrato=0.12 if row["vib"] else 0.0)
    song = Song(Track("bow", instrument)(phrase), bpm=60, seed=271, sample_rate=SR, a4=443.0, loudness=None)
    w = render_score(song.compile()).audio[0]
    if mode == "envelope":
        soften_changes(w, SR, ((0.78, 0.115, 15.0),))
    if mode == "matched":
        soften_changes(w, SR, ((.78, width, 14.),))
    if mode in ("pause", "long"):
        return w, .94, 2.46
    return w, 0.50, 1.06


def measure(folder):
    manifest = json.loads((folder / "violin-checked.json").read_text())
    for name, file in manifest["members"].items():
        if hashlib.sha256((folder / "violin" / name).read_bytes()).hexdigest() != file["sha256"]:
            raise ValueError("unexpected TU-Note file")
    modes = ("separate", "finger", "envelope", "matched", "turn", "dynamic", "long", "pause")
    output = []
    for row in manifest["rows"]:
        split = (
            "fit"
            if set(row["strings"]) <= set("GD") and not row["vib"]
            else ("development" if set(row["strings"]) <= set("GD") else "test")
        )
        result = {}
        source = example(folder, row)
        pause = bow_pause(source[0], SR, start=source[1], end=source[2])
        for mode in ("reference", *modes):
            wave, a, b = source if mode == "reference" else example_synth(row, mode, pause)
            z = edges(wave, a, b)
            result[mode] = [float(z[4]), float(z[5]), float(z[6]), float(z[10] - z[11])]
        output.append(dict(**row, split=split, pause=pause, scores=result))
        if len(output) % 24 == 0:
            print(len(output), flush=True)
    stats = {}
    for split in ("fit", "development", "test"):
        observations = [r for r in output if r["split"] == split and r["art"] == "detached"]
        reference = np.array([r["scores"]["reference"] for r in observations])
        summary = {"count": len(observations), "reference_median": np.median(reference, axis=0).tolist()}
        for name in modes:
            actual = np.array([r["scores"][name] for r in observations])
            summary[name] = np.mean(abs(actual - reference), axis=0).tolist()
        stats[split] = summary
        print(split, summary)
    return dict(fields=["dip_db", "width3_ms", "width10_ms", "high_fraction_change_db"], stats=stats, rows=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    summary = motion(folder)
    print(summary, flush=True)
    result = measure(folder)
    result["motion"] = summary
    (folder / "bow-turns.json").write_text(json.dumps(result, indent=2, allow_nan=False))
