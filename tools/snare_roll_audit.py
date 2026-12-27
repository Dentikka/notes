"""Compare procedural snare gestures with isolated Virtuosity Drums articulations.

Only even layers are evaluated. Crops and seeds are repeated measurements,
never extra recordings. CC position is a proxy for roll intensity.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from notes import RockKit, Song, Track, snare_buzz, snare_flam, snare_roll
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, welch
from snare_contact_audit import BANDS, SR, club, db, previous, rms, settings, start, strike

WIDTH = round(1.4 * SR)
MOD = (2, 9, 18, 35, 65, 120)


def frames(x, n):
    return np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1))


def bands(x):
    f, z = welch(x, SR, nperseg=4096, noverlap=2048)
    return db(np.sqrt(np.add.reduceat(z, np.searchsorted(f, BANDS))[:-1] / z.sum())).clip(-65)


def texture(x):
    if len(x) != WIDTH or not np.isfinite(x).all() or rms(x) < 1.0e-9:
        raise ValueError("invalid roll segment")
    ref = db(rms(x))
    size = round(0.002 * SR)
    y = frames(x, size)
    smooth = gaussian_filter1d(db(y), 1.0)
    p = find_peaks(smooth, prominence=3.0, distance=6, height=ref - 13.0)[0]
    g = np.fft.rfftfreq(len(y), size / SR)
    m = abs(np.fft.rfft((y / y.mean() - 1) * np.hanning(len(y)))) / len(y)
    mod = db(np.sqrt(np.add.reduceat(m * m, np.searchsorted(g, MOD))[:-1])).clip(-80)
    return dict(
        crest_db=db(np.max(abs(x))) - ref,
        spread_db=np.ptp(np.percentile(smooth, [10, 90])),
        peaks_s=len(p) * SR / len(x),
        modulation_db=mod,
        spectrum_db=bands(x),
    )


def short(x):
    y = x[start(x) :]
    z = np.pad(y[:SR], (0, max(0, SR - len(y))))
    e = np.cumsum(z * z)
    t50, t95 = 1000 * np.searchsorted(e, e[-1] * np.array([0.5, 0.95])) / SR
    y = z[: round(0.6 * SR)]
    ref = rms(y[: round(0.25 * SR)])
    peak = np.argmax(frames(y, round(SR * 0.002)))
    return dict(
        t50_ms=t50,
        t95_ms=t95,
        peak_ms=peak * round(0.002 * SR) * 1000 / SR,
        envelope_db=db(frames(y, round(SR * 0.01)) / ref).clip(-60),
        spectrum_db=bands(y),
    )


def reference(x, art):
    if art != "roll":
        return short(x)
    levels = db(frames(x, 441))
    i = np.flatnonzero(levels > np.median(levels) - 14)
    if len(i) < 200:
        raise ValueError("roll too short")
    body = x[i[0] * 441 + round(0.5 * SR) : i[-1] * 441 - round(0.75 * SR)]
    if len(body) < WIDTH:
        raise ValueError("roll too short for comparison")
    parts = [texture(body[k : k + WIDTH]) for k in range(0, len(body) - WIDTH + 1, WIDTH)]
    return {k: np.median([p[k] for p in parts], axis=0) for k in parts[0]}


def sequence(art, v, seed, feel):
    if art == "roll":
        m = snare_roll(3, hits=45, vel=0.23 + 0.4 * v, feel=feel, seed=seed)
    elif art == "flam":
        m = snare_flam(vel=0.35 + 0.6 * v)
    elif art == "buzz":
        m = snare_buzz(vel=0.35 + 0.6 * v)
    else:
        raise ValueError(art)
    s = Song(Track("kit", RockKit())(m), bpm=100, sample_rate=SR, seed=seed, loudness=None).compile()
    return [(round(0.6 * SR * float(e.time)), e.vel) for e in s.events_of("kit")]


def combine(hits, gated):
    mix = np.zeros(hits[-1][0] + SR)
    for i, (at, z) in enumerate(hits):
        if gated and i + 1 < len(hits):
            z = z[: hits[i + 1][0] - at].copy()
            k = min(len(z), round(0.006 * SR))
            z[-k:] *= np.linspace(1.0, 0.0, k)
        mix[at : at + len(z)] += z
    return mix


def test_case(job):
    folder, r, seeds = job
    art = r["art"]
    ref = reference(club(folder / "virt", r), art)

    def score(y):
        pred = texture(y[round(0.2 * SR) : round(0.2 * SR) + WIDTH]) if art == "roll" else short(y)
        return {k: float(np.mean(np.abs(pred[k] - x))) for k, x in ref.items()}

    ctl = settings(r)
    ctl["hit_position"] = 0.6 if art == "roll" else 0.18
    results = {}
    for seed in seeds:
        for name, model, params in [
            ("previous", previous(ctl), {}),
            ("contact", RockKit.acoustic(snare_model="club"), ctl),
        ]:
            seq = sequence(art, r["v"], seed, 1.0)
            hits = [(at, strike(model, v, seed + i, params)) for i, (at, v) in enumerate(seq)]
            results.setdefault(name, []).append(score(combine(hits, False)))
            if name == "contact":
                results.setdefault("gated", []).append(score(combine(hits, True)))
                if art == "roll":
                    seq = sequence(art, r["v"], seed, 0.0)
                    grid = [(at, strike(model, v, seed + i, params)) for i, (at, v) in enumerate(seq)]
                    results.setdefault("grid", []).append(score(combine(grid, False)))
    return dict(
        name=r["name"],
        wires=r["wires"],
        art=art,
        errors={n: {k: float(np.mean([s[k] for s in values])) for k in ref} for n, values in results.items()},
    )


def audit(folder, workers, seeds):
    v = json.loads((folder / "virt.json").read_text())
    rows = [r for r in v if r["art"] in ("flam", "buzz", "roll") and r["id"] % 2 == 0]
    if not rows or len(set(r["sha256"] for r in rows)) != len(rows) or not seeds:
        raise ValueError("check the recording list and seeds")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scores = list(pool.map(test_case, [(folder, r, seeds) for r in rows]))
    summary = {}
    for art in ("roll", "flam", "buzz"):
        items = [r["errors"] for r in scores if r["art"] == art]
        if not items:
            raise ValueError(art)
        summary[art] = dict(
            n=len(items),
            means={
                name: {k: float(np.mean([r[name][k] for r in items])) for k in data} for name, data in items[0].items()
            },
        )
    return dict(seeds=seeds, summary=summary, rows=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[241, 719, 1723])
    args = parser.parse_args()
    result = audit(args.folder, args.workers, args.seeds)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print({k: v["n"] for k, v in result["summary"].items()})
