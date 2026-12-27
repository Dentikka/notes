"""Paired key-up and repeated-key tests on local MAPS ENSTDkCl/Am ISOL files.

The playback clock comes entirely from MIDI. Only the analysis window limits
the render, with extra tail for the band filters. Audio never enters the piano.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

from notes import Piano
from notes.engine import RenderContext, Voice, key_return
from notes.engine.dampers import damper_motions, render_graded, render_release
from notes.performance import read_midi_performance

SR = 44100
CTX = RenderContext(SR, 60.0)
PIANO = Piano.grand(register_model="balanced")
SPLIT = {"fit": (0, 2), "dev": (3,), "test": (1, 4)}
NAMES = ("felt", "longer", "graded", "action")
REPEATS = ("felt", "graded", "lift", "action")


def jobs(root, split, groups):
    for group in groups:
        folder = root / ("ENSTDk" + group[:2]) / group[3:]
        if not folder.exists():
            folder = folder.parent / "ISOL" / folder.name
        index = folder / "index.json"
        hashes = json.loads(index.read_text()) if index.exists() else {}
        paths = sorted(folder.glob("MAPS_ISOL_*.mid"))
        if not paths or (hashes and len(paths) * 2 != len(hashes)):
            raise ValueError(f"Check reference set at {folder}")
        for path in paths:
            seq = read_midi_performance(path)
            key = seq.notes[0].pitch
            if key % 5 not in SPLIT[split]:
                continue
            if any(n.pitch != key for n in seq.notes) or len(seq.notes) != (15 if group.endswith("RE") else 1):
                raise ValueError(path)
            audio = path.with_suffix(".wav")
            if hashes:
                for f in (path, audio):
                    if hashlib.sha256(f.read_bytes()).hexdigest() != hashes[f.name]["sha256"]:
                        raise ValueError(f)
            yield group, audio, seq


def power(x, lo, hi, width=0.025):
    y = sosfilt(butter(3, (lo, hi), btype="bandpass", output="sos", fs=SR), x)
    e = uniform_filter1d(np.mean(y * y, axis=0), round(width * SR))
    return 10 * np.log10(np.maximum(1.0e-16, e))


def voice(note, motion=()):
    k = note.pitch
    return Voice(440.0 * np.exp2((k - 69) / 12.0), k, note.key_offset - note.onset, note.velocity / 127.0, {}, motion)


def play(v, limit, seed, method):
    rng = np.random.default_rng(seed)
    if method in ("felt", "longer"):
        y = render_release(
            PIANO._render_key,
            v,
            CTX,
            rng,
            limit=limit,
            release=0.2088 if method == "longer" else PIANO.release,
            felt=True,
        )
    else:
        y = render_graded(PIANO._render_key, v, CTX, rng, limit=limit, release=PIANO.release)
    return y, rng


def compare_envelope(audio, starts, band, off, long):
    # Floor shared by all predictions. Measure relative to the sounding
    # band just before release for long notes, or to the attack for ST.
    t = np.arange(-0.120, 0.505 if long else 0.705, 0.005)
    levels = []
    for i, (signal, start) in enumerate(zip(audio, starts, strict=True)):
        env = power(signal, *band)
        at = np.rint(SR * (start + off + t)).astype(int)
        row = np.where((at >= 0) & (at < len(env)), env[at.clip(0, len(env) - 1)], np.nan)
        ref = (
            np.median(row[(t > -0.11) & (t < -0.04)])
            if long
            else np.median(env[round(SR * start) + 662 : round(SR * start) + 2426])
        )
        if i == 0:
            snr = ref - np.median(env[round(SR * (start - 0.24)) : round(SR * (start - 0.095))])
            if not np.isfinite(snr) or snr < 15 or ref < -82:
                return None
            floor = max(-48, -snr + 8)
        levels.append(np.maximum(row - ref, floor))
    levels = np.asarray(levels)
    use = (t >= 0.005) & (t <= (0.50 if long else 0.70)) & np.isfinite(levels).all(0)
    if use.sum() < 38:
        return None
    diff = levels[1:, use] - levels[0, use]
    return np.mean(np.abs(diff), axis=1).tolist()


def isolated(x, note):
    gate = note.key_offset - note.onset
    off = note.offset - note.onset
    lift = off - gate
    motion = ((0.0, 1.0),) if note.pitch >= 89 else (((0.0, 1.0), (lift, 0.0)) if lift > 0 else ())
    v = voice(note, motion)
    seed = 433 + note.pitch
    audio = [x]
    for method in NAMES[:-1]:
        y, rng = play(v, 0.84 + lift, seed, method)
        audio.append(y[None, :])
    audio.append(key_return.add_return(y.copy(), v, CTX, rng, PIANO.level)[None, :])
    starts = [note.onset, 0.0, 0.0, 0.0, 0.0]
    f = v.freq
    result = {}
    if note.pitch < 89:
        for name, band in [("H1", (max(0.80 * f, 20.0), 1.38 * f)), ("upper", (1.65 * f, min(13000.0, 5.5 * f)))]:
            err = compare_envelope(audio, starts, band, off, gate > 1.0)
            if err is not None:
                result[name] = err
    elif gate > 1.0:
        values = []
        for signal, start in zip(audio, starts, strict=True):
            front = power(signal, 35.0, 12000.0)
            level = np.max(front[round(SR * start) : round(SR * (start + 0.12))])
            tail = power(signal, 48.0, 270.0)
            pos = round(SR * (start + gate))
            values.append(float(np.max(tail[pos : pos + round(0.21 * SR)]) - level))
        result["knock"] = values
    return result


def repeat_levels(x, seq):
    f = voice(seq.notes[0]).freq
    z = power(x, max(0.78 * f, 21.0), min(9600.0, 4.5 * f), 0.011)
    arr = []
    for note in seq.notes:
        i = round(note.onset * SR)
        arr.append([np.median(z[i + 573 : i + 1940]), np.median(z[i - 1279 : i - 397])])
    a, b = np.asarray(arr).T
    return a[1:] - a[0], np.minimum(45.0, a[1:] - b[1:])


def repeated(x, seq):
    events = [SimpleNamespace(pitch=n.pitch, time=n.onset, end=n.key_offset) for n in seq.notes]
    points = [(c.time, c.value / 127.0) for c in seq.controls if c.number == 64]
    motions = [damper_motions(events, points, SimpleNamespace(seconds=float), 8.0, reopen=m) for m in (False, True)]
    end = events[-1].end + 0.12
    signals = np.zeros((4, round(SR * end)))
    for i, n in enumerate(seq.notes):
        start = round(n.onset * SR)
        limit = end - n.key_offset
        cache = {}
        for j, name in enumerate(REPEATS[:3]):
            motion = motions[int(j == 2)].get(i, ()) if n.pitch < 89 else ((0.0, 1.0),)
            v = voice(n, motion)
            ident = (j == 0, motion)
            if ident not in cache:
                cache[ident] = play(v, limit, 4201 + i, name)
            y, rng = cache[ident]
            signals[j, start : start + len(y)] += y[: signals.shape[1] - start]
        action = key_return.add_return(y.copy(), v, CTX, rng, PIANO.level)
        signals[3, start : start + len(action)] += action[: signals.shape[1] - start]
    ref = np.array(repeat_levels(x, seq))
    diff = np.array([repeat_levels(y[None, :], seq) for y in signals]) - ref
    return {"strike": np.abs(diff[:, 0]).mean(1).tolist(), "gap": np.abs(diff[:, 1]).mean(1).tolist()}


def check(job):
    group, path, seq = job
    sr, raw = wavfile.read(path)
    if sr != SR or raw.ndim != 2 or raw.dtype != np.int16:
        raise ValueError(path)
    x = raw.astype(float).T / 32768.0
    note = seq.notes[0]
    scores = repeated(x, seq) if group.endswith("RE") else isolated(x, note)
    return dict(
        group=group, file=path.stem, key=note.pitch, velocity=note.velocity, pedal="_S1_" in path.name, **scores
    )


def summary(rows):
    for group in sorted({r["group"] for r in rows}):
        section = [r for r in rows if r["group"] == group]
        print(group, len(section), "columns", REPEATS if group.endswith("RE") else NAMES)
        for field in ("H1", "upper", "strike", "gap", "knock"):
            selected = [r for r in section if field in r]
            if not selected:
                continue
            for pedal in (None, False, True):
                data = [r[field] for r in selected if pedal is None or r["pedal"] == pedal]
                if not data:
                    continue
                if field == "knock":
                    data = np.array(data)
                    print("peak relative to attack (ref first)", np.round(np.median(data, axis=0), 2))
                    data = np.abs(data[:, 1:] - data[:, :1])
                print(field, "all" if pedal is None else int(pedal), len(data), np.round(np.mean(data, axis=0), 2))


def per_key(rows, groups, fields):
    """Equal weight per keyboard key. A missing band never scores as zero error."""
    by_pitch = {}
    for row in rows:
        if row["group"] not in groups:
            continue
        scores = [row[f] for f in fields if f in row]
        if scores:
            by_pitch.setdefault(row["key"], []).append(np.mean(scores, axis=0))
    if not by_pitch:
        return None
    pitches = sorted(by_pitch)
    means = np.array([np.mean(by_pitch[k], axis=0) for k in pitches])
    delta = means[:, 0] - means[:, -1]
    ids = np.random.default_rng(954).integers(len(pitches), size=(12000, len(pitches)))
    interval = np.percentile(delta[ids].mean(axis=1), [2.5, 97.5])
    # Keep both the greatest remaining mismatch and the largest regression.
    cases = sorted(
        (
            dict(key=k, n=len(by_pitch[k]), errors_db=s.tolist(), improvement_db=float(v))
            for k, s, v in zip(pitches, means, delta, strict=True)
        ),
        key=lambda case: case["errors_db"][-1],
        reverse=True,
    )
    return dict(
        n=sum(map(len, by_pitch.values())),
        keys=len(pitches),
        means=means.mean(axis=0).tolist(),
        paired_delta_ci=interval.tolist(),
        wins=int(sum(delta > 0)),
        largest_loss=min(cases, key=lambda case: case["improvement_db"])["key"],
        cases=cases,
    )


def diagnose(rows):
    result = {}
    for group in ("Cl-ST", "Cl-NO", "Cl-ST+Cl-NO", "Am-ST", "Cl-RE", "Am-RE"):
        groups = group.split("+")
        if not set(groups).issubset({r["group"] for r in rows}):
            continue
        tests = {"strike": ("strike",), "gap": ("gap",)} if group.endswith("RE") else {"release": ("H1", "upper")}
        for label, fields in tests.items():
            report = per_key(rows, groups, fields)
            if report is not None:
                result[group + " " + label] = report
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=SPLIT, default="test")
    parser.add_argument("--groups", nargs="+", default=["Cl-ST", "Cl-NO", "Am-ST", "Cl-RE", "Am-RE"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    work = list(jobs(a.root, a.split, a.groups))
    rows = []
    with ProcessPoolExecutor(a.workers) as pool:
        for i, row in enumerate(pool.map(check, work), 1):
            rows.append(row)
            if i % 50 == 0:
                print(i, len(work), flush=True)
    if not rows:
        raise ValueError("No matching notes")
    a.out.write_text(
        json.dumps(
            dict(split=a.split, isolated=NAMES, repeated=REPEATS, rows=rows, by_key=diagnose(rows)),
            indent=2,
            allow_nan=False,
        )
    )
    summary(rows)


if __name__ == "__main__":
    main()
