"""Evaluate the piano return control on isolated MAPS repetitions.

No per-hit alignment. Keep the legacy first-note score, a robust score and
adjacent changes side by side. Split by key before selecting the dynamic.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from notes.engine.restrike import strikes
from restrike_audit import CLOCK, SR, cases, observations, power, render, voice
from restrike_report import first_window
from scipy.io import wavfile

SETTINGS = (0.0, 0.5, 1.0)


def affected(seq):
    """Count active contacts on either key using the actual engine clock."""
    events = [SimpleNamespace(pitch=n.pitch, time=n.onset, end=n.key_offset, vel=n.velocity / 127.0) for n in seq.notes]
    return sum(s.travel < 1.0 for s in strikes(events, CLOCK, SR, 1.0, 1.0, 0.5).values())


def profile(x, seq, group="RE"):
    """Use a fixed MIDI clock and stop before the next note can enter."""
    notes = seq.notes
    times = np.array([n.onset for n in notes])
    interval = {"RE": 0, "TR1": 1, "TR2": 2}[group]
    step = 2 if interval else 1
    pattern = [notes[0].pitch + i * interval for i in range(step)] if notes else []
    if len(notes) != 15 * step or [n.pitch for n in notes] != pattern * 15 or np.any(np.diff(times) < 0.025):
        if interval:
            raise ValueError("Expected 15 separated pairs of alternating keys")
        raise ValueError("Expected 15 separated repetitions of one key")
    f = voice(notes[0]).freq
    z = power(x, max(0.78 * f, 21.0), min(9600.0, 4.5 * f), 0.007 if interval else 0.011)
    on = np.rint(times * SR).astype(int)
    check = first_window(z, on[0], on[1], group)
    # Use the same filter as in the pilot peak measurement.
    energy = power(x, max(30.0, 0.78 * f), min(12000.0, 5.5 * f), 0.011)
    widths = np.minimum(0.12, 0.75 * np.diff(times, append=times[-1] + 0.2))
    stop = on + np.rint(SR * widths).astype(int)
    if stop[-1] > len(energy):
        raise ValueError("Truncated final stroke")
    peak = np.array([np.percentile(energy[i + 220 : j], 85) for i, j in zip(on, stop, strict=True)])
    obs = observations(x, seq, step)
    levels = np.r_[np.zeros(step), obs["level"]].reshape(-1, step)
    peak = peak.reshape(-1, step)
    obs.update(
        centred=(levels - np.median(levels, axis=0)).ravel(),
        adjacent=np.diff(levels, axis=0).ravel(),
        peak=(peak - np.median(peak[:5], axis=0)).ravel(),
        adjacent_peak=np.diff(peak, axis=0).ravel(),
    )
    return check, obs


def measure(job):
    mic, group, path, seq = job
    rate, x = wavfile.read(path)
    if rate != SR or x.ndim != 2 or x.dtype != np.int16:
        raise ValueError(path)
    anchor, ref = profile(x.astype(float).T / 32768.0, seq, group)
    errors = {k: [] for k in ref}
    for strength in SETTINGS:
        _, trial = profile(render(seq, 1.0, 1.0, reset=strength), seq, group)
        for k in ref:
            errors[k].append(float(np.mean(abs(trial[k] - ref[k]))))
    return dict(
        name=path.stem,
        group=group,
        changed=int(affected(seq)),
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
        ("semitone", lambda r: r["group"] == "TR1"),
        ("tone", lambda r: r["group"] == "TR2"),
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
    parser.add_argument(
        "--trills", action="store_true", help="Evaluate alternating keys affected by the return control"
    )
    args = parser.parse_args()
    jobs = [
        j
        for j in cases(args.folder, args.split, args.trills)
        if (affected(j[3]) if args.trills else j[3].notes[0].velocity < 52 and 30 < j[3].notes[0].pitch < 89)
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
