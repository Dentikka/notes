"""Evaluate the first 80 ms, body and tail against isolated bass notes.

Supply the JSON manifest accepted by bass_technique_audit.py. A fitted profile
is optional and frozen. Both Studio sources get the same controls. The default
alignment remains in the output even when a quiet precursor is detected.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import bass_technique_audit as ba
import numpy as np
from notes.engine.bass import STYLES
from notes.engine.bass_profile import validate_profile
from scipy.signal import stft

SR = ba.SR
SOURCES = ("articulated", "fixed", "travel")
BANDS = (256, 1024, 2048)


def pitch_evidence(x, midi):
    """Report a neighbouring pitch only when its low modes support it.

    A nominal pitch may be absent, mistuned or covered by noise. A lone
    high partial is not enough to suggest a new label. Diagnostic only.
    """
    base = 440.0 * 2 ** ((midi - 69) / 12)
    grid = base * 2.0 ** (np.arange(-148.0, 149.0) / 1200.0)
    multiples = np.arange(1.0, 9.0)[:, None]
    bins = np.fft.rfftfreq(65536, 1.0 / SR)
    estimates = []
    for offset in (0.05, 0.12, 0.19, 0.26, 0.33):
        frame = x[round(SR * offset) : round(SR * (offset + 0.20))]
        if len(frame) < 0.19 * SR:
            break
        p = abs(np.fft.rfft(frame * np.hanning(len(frame)), 65536)) ** 2
        if p.sum() < 1.0e-14:
            continue
        scores = np.interp(multiples * grid, bins, p)
        best = int(np.argmax(np.sum(np.sqrt(scores), axis=0)))
        if best in (0, len(grid) - 1):
            continue
        f = grid[best]
        harmonic = np.rint(bins / f)
        near = abs(bins - harmonic * f) < min(0.23 * f, 8.0)
        low = near & (harmonic >= 1) & (harmonic <= 2)
        share = p[low].sum() / p.sum()
        if share > 0.16 and p[near & (harmonic >= 1)].sum() > 0.59 * p.sum():
            estimates.append(float(f))
    out = dict(estimate_hz=None, semitones=None, frames=len(estimates))
    if len(estimates) >= 3:
        cents = 1200.0 * np.log2(np.array(estimates) / base)
        median = float(np.median(cents))
        shift = round(median / 100.0)
        if abs(median - 100 * shift) <= 35 and np.sum(abs(cents - 100 * shift) <= 35) >= 3:
            out.update(estimate_hz=float(np.median(estimates)), semitones=shift)
    return out


def before_attack(x, later):
    """Check for a long weak interval before a distinct, sustained rise."""
    if not 0.055 * SR < later < 0.39 * SR:
        return False
    before = x[: later - round(0.006 * SR)]
    after = x[later : later + round(0.038 * SR)]
    # Require both a substantial jump and energy in the second half.
    return ba.db(after) - ba.db(before) > 8.5 and ba.db(after[len(after) // 2 :]) - ba.db(before) > 6.0


def additional_onset(case, x, start):
    """Use only the recording and known MIDI key to check a suspected false onset."""
    if len(x) != ba.SPAN:
        return None
    y, later = ba.read(case, threshold=0.3)
    if len(y) != ba.SPAN or not before_attack(x, later - start):
        return None
    pitch = ba.tuning(y, 440.0 * 2 ** ((case["pitch"] - 69) / 12))
    if pitch is None:
        return None
    return y, later, pitch


def describe(wave, hz):
    y = ba.normalized(wave)
    envelope = y[: 8 * 441].reshape(-1, 441)
    level = 10 * np.log10(np.maximum(np.mean(envelope**2, axis=1), 1.0e-10))
    # Three time resolutions reduce the dependence on any single STFT grid.
    spectra = {}
    for section, (start, end) in ba.WINDOWS.items():
        u = y[round(start * SR) : round(end * SR)]
        spectra[section] = [abs(stft(u, SR, nperseg=n)[2]) for n in BANDS]
    low = y[: round(0.021 * SR)]
    p = abs(np.fft.rfft(low * np.hanning(len(low)), 8192))
    peak = float(np.argmax(p[: round(620 * 8192 / SR)]) * SR / 8192)
    high = ba.impact(y, hz)
    return spectra, level, peak, high


def errors(a, b):
    spectra, level, knock, (tone, peak) = a
    test, shape, impact, (colour, time) = b
    sc = {}
    for part in spectra:
        distances = [
            np.linalg.norm(v - u) / max(1.0e-16, np.linalg.norm(u))
            for u, v in zip(spectra[part], test[part], strict=True)
        ]
        sc[part] = float(np.mean(distances))
    return dict(
        **sc,
        rms_db=float(np.mean(abs(level - shape))),
        peak_ms=abs(time - peak),
        low_peak_hz=abs(impact - knock),
        signature_db=float(abs(tone - colour).mean()),
        level_bias_db=(shape - level).tolist(),
        tone_bias_db=(colour - tone).tolist(),
    )


def evaluate(job):
    case, profile, seed = job
    x, start, hz, earlier = ba.locate(case, retry_onset=True)
    row = {k: case[k] for k in ("bass", "string", "fret", "mode", "pitch", "sha256")}
    row.update(start=start, frequency=hz, previous_start=earlier, seed=seed)
    anchors = {}
    if hz is None:
        row["rejected"] = "short window" if len(x) != ba.SPAN else "unsupported pitch"
        row["pitch_evidence"] = pitch_evidence(x, case["pitch"])
    else:
        anchors["original"] = (x, hz)
    replacement = additional_onset(case, x, start)
    if replacement is not None:
        y, later, pitch = replacement
        row.update(corrected_start=later, corrected_frequency=pitch)
        anchors["corrected"] = (y, pitch)
    for tag, (wave, f) in anchors.items():
        features = describe(wave, f)
        result = {}
        for source in SOURCES:
            if source == "articulated":
                y = ba.render(case, "articulated", f, seed)
            else:
                y = ba.render(case, "studio", f, seed, profile=profile, strike_model=source)
            result[source] = errors(features, describe(y, f))
        row[tag] = result
    return row


def summarize(rows, check):
    """Group by gesture. Each row retains the instrument ID."""
    data = [(r, r.get("corrected") if check and "corrected" in r else r.get("original")) for r in rows]
    metrics = ("attack", "early", "tail", "rms_db", "peak_ms", "low_peak_hz", "signature_db")
    result = {}
    for label in ("all", *STYLES):
        keep = [x for r, x in data if x and label in ("all", r["mode"])]
        if not keep:
            continue
        a = np.array([[[x[s][m] for m in metrics] for s in SOURCES] for x in keep])
        means = {s: dict(zip(metrics, y.tolist(), strict=True)) for s, y in zip(SOURCES, a.mean(0), strict=True)}
        wins = dict(zip(metrics, (a[:, 2] < a[:, 1]).sum(0).tolist(), strict=True))
        result[label] = dict(n=len(keep), mean=means, wins_vs_fixed=wins)
    return result


def audit(cases, profiles=None, seed=4433, workers=1):
    if not cases or workers < 1:
        raise ValueError("supply reference notes and a positive worker count")
    hashes = {c["sha256"] for c in cases}
    if len(hashes) != len(cases):
        raise ValueError("duplicate reference")
    if profiles is not None:
        if profiles["styles"] != list(STYLES):
            raise ValueError("unexpected gesture order")
        if hashes.intersection(profiles["sources"]):
            raise ValueError("calibration recording reused in the audit")
    jobs = []
    for j, c in enumerate(cases):
        profile = validate_profile(profiles["profiles"][str(c["bass"])]) if profiles is not None else ()
        jobs.append((c, profile, seed + j))
    if workers == 1:
        rows = list(map(evaluate, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(evaluate, jobs, chunksize=4))
    return dict(seed=seed, original=summarize(rows, False), checked=summarize(rows, True), notes=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--seed", type=int, default=4433)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    profiles = json.loads(args.profiles.read_text()) if args.profiles else None
    result = audit(json.loads(args.manifest.read_text()), profiles, args.seed, args.workers)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result["original"].get("all", {})))
