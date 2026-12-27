"""Audit one-stroke recordings of chords on a steel-string acoustic.

The reference label specifies a chord but not the exact fingering. Estimate
one common shape per chord and fingering group using sustained spectral
peaks. Report the top-two margin. Every synthetic variant gets that same
shape, velocity and seed per wire and fret. No reference waveform is mixed
or rendered. Intended for isolated single sweeps, not repeated strumming.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from notes import Song, SteelGuitar, Track, strum
from notes.engine import RenderContext, Voice
from notes.engine.coil import OPEN
from notes.engine.steel_sweep import response
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, resample_poly, sosfilt

sr = 48000
BPM = 100
VARIANTS = ("responsive", "concert", "sweep_path", "stroke")


def hz(k):
    return 440.0 * np.exp2((np.asarray(k) - 69) / 12.0)


def db(y):
    return 20 * np.log10(np.maximum(abs(y), 1.0e-9))


def power(y):
    return db(np.sqrt(np.maximum(0.0, y)))


def norm(y):
    return np.sqrt(np.mean(y * y, axis=-1))


def recording(case):
    path = Path(case["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError(f"check WAV hash for {path.name}")
    rate, y = wavfile.read(path)
    if rate != 44100 or y.ndim != 1:
        raise ValueError("expected 44.1 kHz mono")
    if y.dtype.kind == "i":
        y = y.astype(float) / 2 ** (y.dtype.itemsize * 8 - 1)
    if not np.all(np.isfinite(y)) or np.max(abs(y)) < 1.0e-7:
        raise ValueError("silent or nonfinite chord")
    return resample_poly(y.astype(float), sr, rate)


names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# main barre, open and compact grips; all semitones, low string first
forms = {
    False: [
        (4, "022100"),
        (9, "x02220"),
        (2, "xx0232"),
        (0, "x32010"),
        (7, "320003"),
        (7, "320033"),
        (0, "332010"),
        (9, "002220"),
        (2, "x00232"),
        (4, "xx2100"),
        (9, "xx2220"),
    ],
    True: [
        (4, "022000"),
        (9, "x02210"),
        (2, "xx0231"),
        (4, "xx2000"),
        (9, "002210"),
        (2, "x00231"),
        (0, "x31013"),
        (7, "310033"),
    ],
}


def grips(symbol):
    root = names.index(symbol.rstrip("m"))
    for base, spec in forms[symbol.endswith("m")]:
        k = (root - base) % 12
        pos = np.array([(int(i) + k) if i != "x" else -1 for i in spec])
        if max(pos) > 12:
            continue
        wires = np.flatnonzero(pos >= 0)
        pitches = np.array(OPEN[::-1])[wires] + pos[wires]
        allowed = np.array([0, 3 if symbol.endswith("m") else 4, 7])
        if not np.all(np.isin((pitches - root) % 12, allowed)):
            continue
        yield pos, pitches


def evidence(pitched):
    # A note should stand above nearby partials. Compare chord duration and early sustain.
    a = pitched[1:12]
    db0 = db(a / np.maximum(a.max(1, keepdims=True), 1.0e-10))
    return np.quantile(db0, 0.65, 0)


def rank(symbol, e):
    options = []
    for pos, pitches in grips(symbol):
        ids = pitches - 36
        score = np.mean(e[ids].clip(-40.0, 0.0))
        # Prefer grips that explain strong low-register content
        strong = 10 ** (e[:38] / 12.0)
        accounted = np.unique(np.r_[ids, ids + 12, ids + 19, ids + 24, ids + 28, ids + 31])
        floor = ids[0]
        residue = 1.0 - strong[np.intersect1d(accounted, np.arange(len(strong)))].sum() / max(1.0e-8, strong.sum())
        score += (
            0.17 * e[floor] + 0.124 * e[ids[-1]] - 0.2 * min(pos[pos >= 0]) - 0.80 * (6 - len(ids)) - 18.0 * residue
        )
        score -= 6.0 * np.max(np.r_[0.0, strong[: max(0, floor - 1)]])
        options.append((score, pos, pitches))
    return sorted(options, key=lambda c: -c[0])


BANDS = (70, 170, 310, 520, 880, 1450, 2350, 3700, 5900, 9400)
EDGES = [
    (0, 12),
    (12, 25),
    (25, 40),
    (40, 55),
    (55, 75),
    (75, 96),
    (96, 140),
    (140, 220),
    (240, 340),
    (400, 510),
    (620, 760),
    (900, 1060),
    (1250, 1480),
    (1650, 1800),
    (1890, 2110),
]


def reference(samples):
    n = sr // 1000
    length = len(samples) // n
    rms = norm(samples[: n * length].reshape(length, n))
    dbm = db(np.sqrt(np.maximum(1.0e-16, uniform_filter1d(rms**2, 10))))
    ix = np.argmax(dbm > np.max(dbm[: min(2000, length)]) - 18.0)
    return ix


def energy(y):
    # Causal analysis band powers with one millisecond integration.
    rows = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:], strict=True):
        z = sosfilt(butter(3, (lo, hi), btype="bandpass", fs=sr, output="sos"), y)
        rows.append(np.mean(z[: len(z) // 48 * 48].reshape(-1, 48) ** 2, axis=1))
    return np.stack(rows, 1)


def average(spec, windows=EDGES):
    return np.stack([spec[i:j].mean(axis=0) for i, j in windows])


def analyse(y):
    """Align the acoustic attack and measure the following 2.11 seconds."""
    if len(y) < round(sr * 2.15):
        raise ValueError("short chord")
    start = reference(y)
    tail = y[start * 48 : (start + 2160) * 48]
    if len(tail) < round(sr * 2.11):
        raise ValueError("insufficient decay window")
    p = average(energy(tail))
    total = power(p.sum(1))
    trajectory = (total - power(p[7:9].sum(1).mean())).clip(-35, 14)
    spectrum = np.maximum(-45, power(p) - total[:, None])
    treble = power(p[:, 5:].sum(1)) - total
    return dict(trajectory=trajectory, spectrum=spectrum, treble=treble)


def identify(y):
    rms = norm(y[: len(y) // 48 * 48].reshape(-1, 48))
    smooth = db(np.sqrt(uniform_filter1d(rms**2, 11).clip(1.0e-16)))
    start = max(0, int(np.argmax(smooth > np.percentile(smooth, 99.5) - 20.0)) - 60)
    x = y[start * 48 : (start + 1200) * 48]
    if len(x) < sr * 1.2:
        raise ValueError("insufficient chord evidence")
    spec = abs(np.fft.rfft(x.reshape(-1, 4800) * np.hanning(4800), 8192, axis=1))
    bins = np.fft.rfftfreq(8192, 1 / sr)
    pitches = np.max(
        np.stack(
            [np.array([np.interp(hz(np.arange(36, 94)) * q, bins, s) for s in spec]) for q in (0.987, 1.0, 1.013)]
        ),
        0,
    )
    return evidence(pitches)


def assign(cases):
    groups = {}
    features = []
    for j, c in enumerate(cases):
        y = recording(c)
        groups.setdefault((c["split"], c["label"], c["variant"]), []).append((j, identify(y)))
        features.append(analyse(y))
    out = [None] * len(cases)
    for (split, label, _), matches in groups.items():
        ranked = rank(label, np.mean([p for j, p in matches], 0))
        best, shape, _ = ranked[0]
        margin = float(best - ranked[1][0]) if len(ranked) > 1 else None
        for j, _ in matches:
            form = [int(x) if x >= 0 else None for x in shape]
            out[j] = dict(cases[j], frets=form, margin=margin, split=split)
    return out, features


def pluck(job):
    model, wire, fret, seed = job
    inst = getattr(SteelGuitar, model)()
    key = OPEN[wire - 1] + fret
    # Long common gate. The measurement ends before any key-up.
    v = Voice(hz(key), key, 2.4, 0.63, dict(string=wire))
    lead, y = inst.voice_with_lead(v, RenderContext(sr, BPM), np.random.default_rng(seed + wire * 40 + fret))
    return (model, wire, fret), (lead, y)


def schedule(row, variant):
    style = "even" if variant in ("responsive", "concert") else "brush" if row["speed"] == "normal" else "quick"
    phrase = strum(row["frets"], dur=5, vel=0.63, direction=row["direction"], stroke=style)
    s = Song(Track("strum", SteelGuitar.concert())(phrase), bpm=BPM, sample_rate=sr).compile()
    return sorted(s.events, key=lambda e: e.time)


def performance(row, bank, variant):
    """Apply the exact DSL clock to separately excited procedural strings."""
    take = np.zeros(round(sr * 2.42))
    model = "responsive" if variant == "responsive" else "concert"
    for e in schedule(row, variant):
        wire = e.param("string")
        fret = int(e.pitch) - OPEN[wire - 1]
        lead, y = bank[model, wire, fret]
        if variant == "stroke":
            y = response(y, sr, e.param("strum_touch"))
        gain = 10.0 ** (e.param("source_gain_db", 0.0) / 20.0)
        start = round(sr * (0.05 + float(e.time) * 60.0 / BPM))
        if lead is not None:
            take[start - len(lead) : start] += gain * lead
        take[start:] += gain * y[: len(take) - start]
    return take


def error(a, b):
    level = abs(a["trajectory"] - b["trajectory"])
    shape = abs(a["spectrum"] - b["spectrum"])
    hi = abs(a["treble"] - b["treble"])
    return dict(
        rise=float(level[:7].mean()),
        early=float(shape[:7].mean()),
        shape=float(shape[7:].mean()),
        decay=float(level[9:].mean()),
        edge=float(hi[:7].mean()),
    )


def summary(rows):
    out = {}
    for category in ("all", "normal_down", "normal_up", "fast_down", "fast_up", "clear"):
        group = [
            q
            for q in rows
            if category == "all"
            or q["speed"] + "_" + q["direction"] == category
            or category == "clear"
            and q["margin"] is not None
            and q["margin"] >= 2.0
        ]
        if not group:
            continue
        labels = [r["label"] for r in group]
        scores = {}
        for metric in group[0][VARIANTS[0]]:
            a = np.array([[r[k][metric] for k in VARIANTS] for r in group])
            delta = a[:, 0] - a[:, -1]
            cells = np.array([[np.sum(delta[np.array(labels) == s]), labels.count(s)] for s in sorted(set(labels))])
            sample = np.random.default_rng(907).integers(len(cells), size=(5000, len(cells)))
            total = cells[sample].sum(1)
            scores[metric] = dict(
                mean=a.mean(0).tolist(),
                wins=int((delta > 0).sum()),
                interval=np.percentile(total[:, 0] / total[:, 1], [2.5, 97.5]).tolist(),
            )
        out[category] = dict(n=len(group), scores=scores)
    return out


def evaluate(manifest, split, seed, workers):
    if len({c["sha256"] for c in manifest}) != len(manifest):
        raise ValueError("duplicate recording")
    cases = []
    for c in manifest:
        if c["speed"] not in ("normal", "fast"):
            continue
        if c["split"] == "Test":
            if split == "test":
                cases.append(c)
        elif c["split"] == "Train":
            odd = names.index(c["label"].rstrip("m")) % 2
            if split == ("development" if odd else "fit"):
                cases.append(c)
    if not cases:
        raise ValueError("no strikes for requested split")
    rows, features = assign(cases)
    positions = {(6 - i, f) for r in rows for i, f in enumerate(r["frets"]) if f is not None}
    jobs = [(m, w, f, seed) for m in ("responsive", "concert") for w, f in sorted(positions)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        bank = dict(pool.map(pluck, jobs))
    for row, observed in zip(rows, features, strict=True):
        for label in VARIANTS:
            row[label] = error(observed, analyse(performance(row, bank, label)))
    return dict(seed=seed, split=split, variants=VARIANTS, summary=summary(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("test", "fit", "development"), default="test")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2401)
    args = parser.parse_args()
    result = evaluate(json.loads(args.manifest.read_text()), args.split, args.seed, args.workers)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result["summary"]["all"])
