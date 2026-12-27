"""Fit one compact electric pickup layout per labeled direct-input setup.

Use only isolated notes. Supply a separate calibration manifest with
layout_site (neck/bridge/mixed) and wide (true/false) on every record.
The optimizer sees normalized harmonic levels, never sample targets.
"""

import argparse
import json
from dataclasses import asdict, fields
from pathlib import Path

import electric_launch_audit as ea
import numpy as np
from notes import PickupLayout, SingleCoilGuitar
from notes.engine.pickup_layout import BOUNDS, gains
from scipy.optimize import least_squares

H = np.arange(1.0, 13.0)
TIMES = np.arange(0.04, 0.44, 0.04)
SITES = {"neck": (0.249, 0.001), "bridge": (0.066, 0.04), "mixed": (0.157, 0.176)}
sr = ea.SR
au = ea.ta.au


def db(x):
    return 20 * np.log10(np.maximum(abs(x), 1.0e-9))


def estimate(x, frequencies):
    signal = x[:, au.PRE + round(0.063 * sr) : au.PRE + round(0.323 * sr)]
    dur = signal.shape[-1]
    ft = abs(np.fft.rfft(signal * np.hanning(dur), n=65536))
    grid = np.fft.rfftfreq(65536, 1 / sr)
    out = []
    for z, ref in zip(ft, frequencies, strict=True):
        alt = ref * np.exp2(np.arange(-68.0, 69.0, 0.25) / 1200.0)
        scores = np.interp(alt[None, :] * H[:5, None], grid, z)
        out.append(alt[np.argmax((scores**1.5).sum(0))])
    return np.array(out)


def coeff(x, freq, times=TIMES):
    # Local complex projection, all channels demodulated at exact multiples of f.
    rows = []
    for y, f in zip(x, freq, strict=True):
        n = int(np.clip(np.round(4.5 * sr / f), 580, round(0.053 * sr)))
        off = np.arange(n) - n // 2
        sig = y[np.rint(times[:, None] * sr).astype(int) + au.PRE + off]
        w = np.hanning(n)
        rows.append((sig * w) @ np.exp(-2j * np.pi * off[:, None] * f * H / sr) * 2.0 / w.sum())
    return np.stack(rows)


def relative_db(db):
    return db - 10 * np.log10(np.sum(10 ** (db * 0.1), axis=-1, keepdims=True))


def solve(ids, clean, wide, site, seed):
    reference = SingleCoilGuitar.flex_pick(wide=wide, amplified=False)
    y = np.stack([au.synth(i, reference, seed) for i in ids])
    keys = np.array([ea.ta.OPEN[5 - i // 21] + i % 21 for i in ids])
    hz = 440 * np.exp2((keys - 69.0) / 12.0)
    f = hz[:, None, None]
    r = np.exp2((ids[:, None, None] % 21) / 12.0)
    h = H[None, None, :]
    ref = np.maximum(-55.0, relative_db(db(coeff(clean, estimate(clean, hz)))))
    main = db(coeff(y, hz))
    times = TIMES[None, :, None]
    weights = np.sqrt(np.minimum(1.0, 6.0 / h) * np.clip((ref + 63.0) / 28.0, 0.15, 1.0))
    scales = np.array([0.032, 0.04, 0.045, 0.02, 0.22, 0.21, 2.4, 4.0, 5.0, 3.0, 3.0, 2.0])
    lower, upper = zip(*BOUNDS, strict=True)
    center, spacing = SITES[site]
    if site == "neck" and wide:
        center, spacing = 0.24, 0.046
    prior = np.array([center, spacing, 0.155, 0.029, 0.26, 0.88, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def objective(p):
        colour, _, loss, edge = gains(p, h, r, f, wide)
        est = main + colour - loss * times + edge * np.exp(-times / 0.065)
        err = np.maximum(-55.0, relative_db(est)) - ref
        barrier = max(0.0, p[1] + 0.0001 - 2 * p[0])
        return np.r_[(weights * err).ravel(), 5.0 * (p - prior) / scales, 1.0e5 * barrier]

    best = None
    for start in (0.10, 0.15, 0.22):
        initial = prior.copy()
        initial[2] = start
        result = least_squares(
            objective, initial, bounds=(lower, upper), x_scale=scales, loss="soft_l1", f_scale=3.5, max_nfev=70
        )
        if best is None or result.cost < best.cost:
            best = result
    return PickupLayout(**dict(zip((field.name for field in fields(PickupLayout)), best.x, strict=True)))


def fit(cases, seed=919):
    if not cases or len({c["sha256"] for c in cases}) != len(cases):
        raise ValueError("empty or repeated calibration files")
    result = {"seed": seed, "profiles": {}, "sources": [c["sha256"] for c in cases], "rejected": []}
    for name in sorted({c["profile"] for c in cases}):
        rows = [c for c in cases if c["profile"] == name]
        site = rows[0]["layout_site"]
        wide = rows[0]["wide"]
        if (
            site not in SITES
            or type(wide) is not bool
            or any(c["layout_site"] != site or c["wide"] != wide for c in rows)
        ):
            raise ValueError("inconsistent layout or pickup type")
        takes = []
        for c in sorted(rows, key=lambda a: (-a["string"], a["fret"])):
            take = ea.transfer_note(c)
            if take is None:
                result["rejected"].append(c["member"])
            else:
                takes.append(take)
        if len({i // 21 for i, _ in takes}) < 3 or len({i % 21 for i, _ in takes}) < 3:
            raise ValueError("calibrate at least three strings and three frets")
        ids, x = zip(*takes, strict=True)
        layout = solve(np.array(ids), np.stack(x), wide, site, seed)
        result["profiles"][name] = dict(layout=asdict(layout), wide=wide, site=site, notes=len(ids))
        print(name, len(ids), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=919)
    args = parser.parse_args()
    args.output.write_text(json.dumps(fit(json.loads(args.manifest.read_text()), args.seed), indent=2, allow_nan=False))
