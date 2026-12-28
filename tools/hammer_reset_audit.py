"""Evaluate the piano return control on isolated MAPS repetitions.

No per-hit alignment. Keep the legacy first-note score, a robust score and
adjacent changes side by side. Split by key before selecting the dynamic.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from restrike_audit import SR, cases, observations, power, render, voice
from restrike_report import first_window
from scipy.io import wavfile

SETTINGS = (0.0, 0.5, 1.0)


def profile(x, seq):
    """Use a fixed MIDI clock and stop before the next note can enter."""
    notes = seq.notes
    times = np.array([n.onset for n in notes])
    if len(notes) != 15 or len({n.pitch for n in notes}) != 1 or np.any(np.diff(times) < 0.025):
        raise ValueError("Expected 15 separated repetitions of one key")
    f = voice(notes[0]).freq
    z = power(x, max(0.78 * f, 21.0), min(9600.0, 4.5 * f), 0.011)
    on = np.rint(times * SR).astype(int)
    check = first_window(z, on[0], on[1], "RE")
    # Use the same filter as in the pilot peak measurement.
    energy = power(x, max(30.0, 0.78 * f), min(12000.0, 5.5 * f), 0.011)
    widths = np.minimum(0.12, 0.75 * np.diff(times, append=times[-1] + 0.2))
    stop = on + np.rint(SR * widths).astype(int)
    if stop[-1] > len(energy):
        raise ValueError("Truncated final stroke")
    peak = np.array([np.percentile(energy[i + 220 : j], 85) for i, j in zip(on, stop, strict=True)])
    obs = observations(x, seq, 1)
    levels = np.r_[0.0, obs["level"]]
    obs.update(
        centred=levels - np.median(levels),
        adjacent=np.diff(levels),
        peak=peak - np.median(peak[:5]),
        adjacent_peak=np.diff(peak),
    )
    return check, obs


def measure(job):
    mic, _, path, seq = job
    rate, x = wavfile.read(path)
    if rate != SR or x.ndim != 2 or x.dtype != np.int16:
        raise ValueError(path)
    anchor, ref = profile(x.astype(float).T / 32768.0, seq)
    errors = {k: [] for k in ref}
    for strength in SETTINGS:
        _, trial = profile(render(seq, 1.0, 1.0, reset=strength), seq)
        for k in ref:
            errors[k].append(float(np.mean(abs(trial[k] - ref[k]))))
    return dict(
        name=path.stem,
        mic=mic,
        key=seq.notes[0].pitch,
        velocity=seq.notes[0].velocity,
        pedal=any(c.number == 64 and c.value >= 64 for c in seq.controls),
        anchor=anchor,
        errors=errors,
    )


def summarize(rows):
    groups = {}
    for name, pred in (
        ("all", lambda r: True),
        ("free", lambda r: not r["pedal"]),
        ("pedal", lambda r: r["pedal"]),
        ("weak_first", lambda r: r["anchor"]["compromised"]),
        ("clear_first", lambda r: not r["anchor"]["compromised"]),
    ):
        batch = [r for r in rows if pred(r)]
        if batch:
            groups[name] = dict(
                n=len(batch),
                means={k: np.mean([r["errors"][k] for r in batch], 0).tolist() for k in batch[0]["errors"]},
            )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=("fit", "dev", "test"), default="test")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = [
        j
        for j in cases(args.folder, args.split, False)
        if j[3].notes[0].velocity < 52 and 30 < j[3].notes[0].pitch < 89
    ]
    if not jobs:
        parser.error("No soft repetitions in this split")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(measure, jobs))
    groups = summarize(rows)
    args.out.write_text(
        json.dumps(dict(settings=SETTINGS, split=args.split, groups=groups, rows=rows), indent=2, allow_nan=False)
    )
    for label, q in groups.items():
        print(label, q["n"], np.round(q["means"]["peak"], 2))


if __name__ == "__main__":
    main()
