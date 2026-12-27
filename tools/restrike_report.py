"""Report paired repeat/trill errors and diagnose the first MIDI anchor.

Reads JSONL produced by restrike_audit.py. Keys, dynamics and microphone
positions stay paired across all four candidates. No note is realigned.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from key_lift_audit import SR, power, voice
from restrike_audit import TRIALS, cases
from scipy.io import wavfile


def anchor(job):
    """Check whether the first level window represents a strong initial strike."""
    _, group, path, seq = job
    rate, wav = wavfile.read(path)
    if rate != SR or wav.ndim != 2 or wav.dtype != np.int16:
        raise ValueError(path)
    x = wav.astype(float).T / 32768.0
    note = seq.notes[0]
    f = voice(note).freq
    z = power(x, max(0.78 * f, 21.0), min(9600.0, 4.5 * f), 0.011 if group == "RE" else 0.007)
    t = round(rate * note.onset)
    noise = float(np.median(z[t - 15500 : t - 3000]))
    attack = float(np.median(z[t + 573 : t + 1940])) if group == "RE" else float(np.median(z[t + 353 : t + 1632]))
    peak = float(np.max(z[t : t + round(0.21 * rate)]))
    search = z[t - 2205 : t + round(0.21 * rate)]
    delay = float(np.argmax(search >= peak - 10) * 1.0e3 / rate - 50)
    return dict(
        snr_db=attack - noise,
        peak_minus_anchor_db=peak - attack,
        rise_ms=delay,
        weak=attack - noise < 12.0,
        late=delay > 35.0,
    )


def errors(row, field):
    # First-strike offsets are fixed at zero in the raw arrays. Restore
    # them when calculating the alternate, median-referenced dynamics.
    key = "level" if field == "centred" else field
    try:
        values = np.asarray([row[m][key] for m in ["measured", *TRIALS]], dtype=float)
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError(f"Bad {field} arrays in {row['name']}") from error
    if values.shape != (5, 14 if row["group"] == "RE" else 28) or not np.isfinite(values).all():
        raise ValueError(f"Bad {field} arrays in {row['name']}")
    if field == "centred":
        step = 1 if row["group"] == "RE" else 2
        grouped = np.pad(values, ((0, 0), (step, 0))).reshape(len(values), -1, step)
        values = (grouped - np.median(grouped, axis=1, keepdims=True)).reshape(len(values), -1)
    return np.mean(np.abs(values[1:] - values[:1]), axis=1)


def paired(rows, field):
    """Per-exercise mean. Resample whole root pitches, retaining the group sizes."""
    a = np.stack([errors(q, field) for q in rows])
    pitches = np.array([q["key"] for q in rows])
    keys, counts = np.unique(pitches, return_counts=True)
    by_key = np.stack([a[pitches == k].sum(0) for k in keys])
    delta = by_key[:, 0] - by_key[:, -1]
    ix = np.random.default_rng(411).integers(len(keys), size=(12000, len(keys)))
    ci = np.percentile(delta[ix].sum(1) / counts[ix].sum(1), [2.5, 97.5])
    rank = np.argsort(-a[:, -1])
    return dict(
        means_db=a.mean(0).tolist(),
        difference_db=float((a[:, 0] - a[:, -1]).mean()),
        interval_db=ci.tolist(),
        wins=int((a[:, 0] > a[:, -1]).sum()),
        losses=int((a[:, 0] < a[:, -1]).sum()),
        worst=[dict(file=rows[i]["name"], errors_db=a[i].tolist()) for i in rank[:5]],
    )


def summarize(rows):
    groups = {
        "all": rows,
        "soft": [q for q in rows if q["velocity"] < 44],
        "medium_loud": [q for q in rows if q["velocity"] >= 44],
        "damped_no_pedal": [q for q in rows if q["velocity"] >= 44 and q["key"] < 89 and not q["pedal"]],
        "pedal": [q for q in rows if q["pedal"]],
    }
    for label in ("Cl", "Am", "TR1", "TR2"):
        groups[label] = [q for q in rows if q["mic"] == label or q["group"] == label]
    out = {}
    for name, sel in groups.items():
        if not sel:
            continue
        r = dict(n=len(sel), keys=len({q["key"] for q in sel}))
        for field in ("gap", "level", "centred", "colour"):
            r[field] = paired(sel, field)
        out[name] = r
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--split", choices=["fit", "dev", "test", "all"], default="test")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    names = {q["name"] for q in rows}
    if not rows or len(names) != len(rows) or len({q["group"] == "RE" for q in rows}) != 1:
        raise ValueError("Expected unique cases from one repeat or trill audit")
    report = dict(models=list(TRIALS), groups=summarize(rows))
    if args.reference:
        tasks = list(cases(args.reference, args.split, rows[0]["group"] != "RE"))
        if names != {job[2].stem for job in tasks}:
            raise ValueError("Reference selection differs from the audit")
        checks = {job[2].stem: anchor(job) for job in tasks}
        report["anchors"] = checks
        for label, quiet in [("soft", True), ("medium_loud", False)]:
            subset = [checks[q["name"]] for q in rows if (q["velocity"] < 44) == quiet]
            if subset:
                print(
                    label, len(subset), "weak", sum(x["weak"] for x in subset), "late", sum(x["late"] for x in subset)
                )
    for label, group in report["groups"].items():
        values = [np.round(group[k]["means_db"], 3).tolist() for k in ("gap", "level", "centred", "colour")]
        print(label, group["n"], values, "CI gap", np.round(group["gap"]["interval_db"], 3))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
