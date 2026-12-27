"""Flag extra attacks and neighbour-pitch evidence in isolated bass WAVs.

The original manifest stays untouched. Quiet tails and clicks do not
constitute new note attacks. This checker assumes a monophonic DI source.
"""

import argparse
import json
from pathlib import Path

import bass_technique_audit as ba
import numpy as np
from bass_contact_audit import pitch_evidence
from scipy.signal import butter, sosfiltfilt


def attack_locations(y):
    """Find strong entries from a quiet floor. Require sustained energy after the attack."""
    sr = ba.SR
    hop = round(0.01 * sr)
    n = len(y) // hop
    if n < 12:
        return []
    p = np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1)
    peak = float(np.max(p))
    if peak < 1.0e-14:
        return []
    found = []
    fallback = None
    for i in np.flatnonzero(p >= 0.085 * peak):
        if found and i - found[-1] < 36:
            continue
        if n - i < 12:
            continue
        # The previous note may be present, but require a new 12 dB rise.
        before = np.mean(p[max(0, i - 12) : i - 1]) if i > 1 else 0.0
        section = np.mean(p[i : i + 7])
        if section < 0.032 * peak or np.mean(p[i + 3 : i + 12]) < 0.009 * peak:
            continue
        if section < 16.0 * before:
            # A previous string can still be ringing at the start of the
            # file. Allow an 8 dB entry only in the absence of a strong
            # attack anywhere. Never count that fallback as a second note.
            if fallback is None and section >= 6.31 * before:
                fallback = int(i)
            continue
        found.append(int(i))
    if not found and fallback is not None:
        return [fallback * hop]
    return [i * hop for i in found]


def scan(y, key):
    locations = attack_locations(y)
    rows = []
    for i, start in enumerate(locations):
        end = locations[i + 1] if i + 1 < len(locations) else len(y)
        frame = y[start:end]
        evidence = pitch_evidence(frame, key)
        rows.append(dict(start_sample=start, duration_samples=end - start, **evidence))
    return rows


def inspect(case):
    raw = ba.checked_wave(case)
    y = sosfiltfilt(butter(2, 25.0, fs=ba.SR, btype="highpass", output="sos"), raw)
    strikes = scan(y, case["pitch"])
    row = {k: case[k] for k in ("bass", "string", "pitch", "fret", "mode", "sha256")}
    row.update(strikes=strikes, sample_rate=ba.SR)
    return row


def survey(cases):
    if not cases or len({c["sha256"] for c in cases}) != len(cases):
        raise ValueError("empty or repeated input")
    rows = [inspect(c) for c in cases]
    return dict(
        count=len(rows),
        several=sum(len(r["strikes"]) > 1 for r in rows),
        no_attack=sum(not r["strikes"] for r in rows),
        off_key=sum(any(t["semitones"] in (-1, 1) for t in r["strikes"]) for r in rows),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = survey(json.loads(args.manifest.read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print({k: v for k, v in result.items() if k != "rows"})
