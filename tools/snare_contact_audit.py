"""Audit isolated close snare recordings and synthetic responses.

The caller supplies indexed, hash-checked MuldjordKit 3 or Virtuosity
Drums files. MIDI velocities are layer proxies, not measured stick speeds.
Keep all microphones of one strike, and all its seeds, together.
"""

import argparse
import hashlib
import json
import subprocess
import warnings
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shell_mic_audit as mic
from notes import RockKit
from notes.engine import RenderContext, Voice
from notes.engine.shell_mics import returns
from scipy.io import wavfile
from scipy.signal import resample_poly, stft

SR = 44100
CTX = RenderContext(SR, 100.0)
WIN = (
    (0, 4),
    (4, 10),
    (10, 22),
    (22, 40),
    (40, 75),
    (75, 120),
    (120, 190),
    (190, 280),
    (280, 400),
    (400, 550),
    (550, 750),
)
BANDS = (35, 95, 160, 260, 370, 525, 730, 980, 1310, 1750, 2360, 3220, 4280, 5750, 7900, 10800, 15200)
SINGLE = ("center", "offcenter", "muted", "halfopen", "rimshot")


def check(p, r):
    if hashlib.sha256(p.read_bytes()).hexdigest() != r["sha256"]:
        raise ValueError(f"wrong WAV or FLAC hash for {p.name}")


def studio(r):
    path = Path(r["path"])
    check(path, r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        rate, x = wavfile.read(path)
    if rate != SR or x.ndim != 2 or x.shape[1] != 16:
        raise ValueError("expected sixteen channels at 44.1 kHz")
    y = x[:, [10, 9, 5, 6, 0, 1]].astype(float).T
    if x.dtype.kind == "i":
        y /= 2 ** (x.dtype.itemsize * 8 - 1)
    return np.vstack([y[0] - 0.45 * y[1], y[2:]])


def club(virt, r):
    path = virt / r["name"]
    check(path, r)
    if path.suffix == ".wav":
        with wave.open(str(path), "rb") as f:
            if (f.getsampwidth(), f.getnchannels(), f.getframerate()) != (3, 1, 48000):
                raise ValueError("unexpected roll format")
            # Some headers count the RIFF padding byte in the data chunk.
            raw = np.frombuffer(f.readframes(f.getnframes()), dtype=np.uint8).reshape(-1, 3)
        x = raw.astype(np.int32) @ np.array([1, 256, 65536], np.int32)
        y = resample_poly(((x ^ 8388608) - 8388608) / 8388608.0, 147, 160)
    else:
        import imageio_ffmpeg as ff

        raw = subprocess.check_output(
            [
                ff.get_ffmpeg_exe(),
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                str(SR),
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
        y = np.frombuffer(raw, "<f4").astype(float)
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError("invalid signal")
    return y


def rms(z):
    return np.sqrt(np.mean(z**2))


def db(x):
    return 20 * np.log10(np.maximum(abs(x), 1.0e-10))


def start(x):
    if not len(x) or not np.isfinite(x).all() or not np.any(x):
        raise ValueError("invalid input")
    return int(np.argmax(abs(x) > 0.05 * np.max(abs(x))))


def features(x):
    y = x[start(x) :]
    if len(y) < 0.55 * SR:
        raise ValueError("short hit")
    y = np.pad(y[:SR], (0, max(0, SR - len(y))))
    level = rms(y[: round(0.025 * SR)])
    if level < 1.0e-9:
        raise ValueError("no attack")
    z = y / level
    spectrum = []
    envelope = []
    bins = np.searchsorted(np.fft.rfftfreq(8192, 1.0 / SR), BANDS)
    for a, b in WIN:
        frame = z[round(SR * a / 1000) : round(SR * b / 1000)]
        win = np.hanning(len(frame))
        power = abs(np.fft.rfft(frame * win, 8192)) ** 2 * 2.0 / (8192 * (win @ win))
        spectrum.append(np.maximum(-65.0, db(np.sqrt(np.add.reduceat(power, bins)[:-1]))))
        envelope.append(max(-60.0, db(rms(frame))))
    cumulative = np.cumsum(z * z)
    times = np.searchsorted(cumulative, cumulative[-1] * np.array([0.5, 0.95])) * 1000.0 / SR
    head = z[round(0.002 * SR) : round(0.049 * SR)]
    f = abs(np.fft.rfft(head * np.hanning(len(head)), SR))
    ring = float(np.argmax(f[170:280]) + 170)
    spec = [abs(stft(z[: round(0.55 * SR)], SR, nperseg=n)[2]) for n in (256, 1024, 4096)]
    return dict(
        level=float(db(level)),
        envelope=np.array(envelope),
        bands=np.array(spectrum),
        peak=db(abs(z).max()),
        t50=times[0],
        t95=times[1],
        head=ring,
        stft=spec,
    )


def errors(a, b):
    def mae(x):
        return float(np.mean(abs(x)))

    sc = [np.linalg.norm(x - y) / np.linalg.norm(x) for x, y in zip(a["stft"], b["stft"], strict=True)]
    return dict(
        envelope_db=mae(a["envelope"] - b["envelope"]),
        spectrum_db=mae(a["bands"] - b["bands"]),
        attack_db=mae(a["bands"][:4] - b["bands"][:4]),
        tail_db=mae(a["bands"][5:] - b["bands"][5:]),
        t50_ms=abs(a["t50"] - b["t50"]),
        t95_ms=abs(a["t95"] - b["t95"]),
        crest_db=abs(a["peak"] - b["peak"]),
        head_hz=abs(a["head"] - b["head"]),
        sc=float(np.mean(sc)),
        level_bias=b["level"] - a["level"],
    )


def settings(r):
    return dict(
        wires=0.8 if r["wires"] else 0.0,
        hit_position=float(r["art"] == "offcenter"),
        rimshot=float(r["art"] == "rimshot"),
        snare_mute={"muted": 1.0, "halfopen": 0.5}.get(r["art"], 0.0),
    )


def previous(params):
    return RockKit(resonant_snare=True, wire_brightness=0.32, rimshot=params["rimshot"] or 0.16, wires=params["wires"])


def strike(model, v, seed, controls):
    voice = Voice(0.0, 38, 0.08, v, dict(sound="snare", **controls))
    return model.voice(voice, CTX, np.random.default_rng(seed))


def evaluate(job):
    folder, kind, r, seeds = job
    if kind == "studio":
        channels = studio(r)
        x = channels[0]
        params = dict(wires=0.8, rimshot=0.0)
    else:
        x = club(folder / "virt", r)
        params = settings(r)
    ref = features(x)
    row = {k: r[k] for k in ("id", "v", "sha256")}
    row.update(setup=kind, art=r.get("art", "center"), wires=r.get("wires", True), observed_db=ref["level"])
    for variant, kit, control in (
        ("previous", previous(params), {}),
        ("contact", RockKit.acoustic(snare_model=kind), params),
    ):
        values = []
        for seed in seeds:
            y = strike(kit, r["v"], seed + r["id"], control)
            errors_at_seed = errors(ref, features(y))
            if kind == "studio" and variant == "contact":
                pair_a = returns(y, SR, "snare", 1.0, 0.0)
                pair_b = returns(y, SR, "snare", 0.0, 1.0)
                signal = np.vstack([np.pad(y, (0, pair_a.shape[1] - len(y))), pair_a, pair_b])
                metrics = mic.match(channels[:, start(x) :], signal[:, start(y) :])
                errors_at_seed.update({"mic_" + k: float(v) for k, v in metrics.items()})
            values.append(errors_at_seed)
        row[variant] = {k: float(np.mean([z[k] for z in values])) for k in values[0]}
        row[variant]["seed_results"] = values
    return row


def summarize(rows, trim):
    stats = {}
    for metric in rows[0]["previous"]:
        if metric == "seed_results":
            continue
        a = np.array([[r[k][metric] for k in ("previous", "contact")] for r in rows])
        if metric == "level_bias":
            # A single alignment per kit, determined only from fit centre hits.
            a = abs(a - trim[rows[0]["setup"]])
            metric = "level_db"
        delta = a[:, 0] - a[:, 1]
        ids = np.random.default_rng(1081).integers(len(rows), size=(5000, len(rows)))
        stats[metric] = dict(
            n=len(rows),
            means=a.mean(0).tolist(),
            wins=int((delta > 0).sum()),
            interval=np.percentile(delta[ids].mean(1), [2.5, 97.5]).tolist(),
        )
    return stats


def audit(folder, seeds, workers):
    m = json.loads((folder / "protocol.json").read_text())
    v = json.loads((folder / "virt.json").read_text())
    if not seeds or workers < 1:
        raise ValueError("use positive worker count and at least one seed")
    if len({r["sha256"] for r in m + v}) != len(m) + len(v):
        raise ValueError("duplicate recording")
    jobs = []
    training = []
    for kind, bank in (("studio", m), ("club", v)):
        for row in bank:
            if kind == "studio":
                if row["role"] == "dev":
                    continue
                if row["role"] == "test" and (row["seen"] or row["id"] % 2):
                    raise ValueError("training hit in evaluation set")
                fit = row["role"] == "fit"
            else:
                if row["art"] not in SINGLE:
                    continue
                fit = row["id"] % 2 == 1
                if fit and (row["art"] != "center" or not row["wires"]):
                    continue
            (training if fit else jobs).append((folder, kind, row, seeds))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        calibration = list(pool.map(evaluate, training, chunksize=3))
        rows = list(pool.map(evaluate, jobs, chunksize=3))
    trim = {
        key: np.median(
            [[r[s]["level_bias"] for s in ("previous", "contact")] for r in calibration if r["setup"] == key], axis=0
        ).tolist()
        for key in ("studio", "club")
    }
    groups = {}
    for r in rows:
        key = r["setup"] + "_" + r["art"] + ("_on" if r["wires"] else "_off")
        groups.setdefault(key, []).append(r)
    groups["club_all"] = [r for r in rows if r["setup"] == "club"]
    if not all(groups.values()):
        raise ValueError("no evaluation strikes")
    summary = {k: summarize(group, trim) for k, group in groups.items()}
    stereo = [r["contact"] for r in rows if r["setup"] == "studio"]
    space = {k: float(np.mean([r[k] for r in stereo])) for k in stereo[0] if k.startswith("mic_")}
    return dict(seeds=seeds, trim=trim, summary=summary, space=space, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[241, 719, 1723])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    result = audit(args.folder, args.seeds, args.workers)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(len(result["rows"]), "test hits", result["space"])
