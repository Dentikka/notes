"""Evaluate the gap before a pluck against Guitar-TECHS scale exercises.

Hegel Pedroza, Wallace Abreu, Ryan M. Corey, Iran R. Roman (CC BY 4.0).
https://zenodo.org/records/14963133. Fixed MIDI intervals and gates.
Score one interval before each DI attack. The following note supplies only
the stop and pitch direction. No musical excerpt is needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

from notes import Cabinet, PedalDrive, SingleCoilGuitar
from notes.ears import pick_onsets
from notes.engine import RenderContext, Voice
from notes.engine.coil import OPEN
from notes.engine.instruments.strings import _gate
from notes.engine.pick_return import return_motion
from notes.performance import read_midi_performance

SR = 48000
CTX = RenderContext(SR, 120)
MODEL = SingleCoilGuitar.nickel_neck(amplified=False)
PICKUP = MODEL.inserts()[0]
DRIVE = PedalDrive.rodent(0.71, 0.72)
CAB = Cabinet(model="combo", room=0.0)
HP = butter(3, 65, fs=SR, btype="high", output="sos")


def material(folder, tag, key):
    def checked(channel):
        kind = "midi" if channel == "midi" else key
        path = folder / f"{tag}-{kind}.json"
        manifest = json.loads(path.read_text())
        ext = "mid" if channel == "midi" else "wav"
        name = f"{channel}_{key}.{ext}"
        p = folder / tag / name
        expected = next(v["sha256"] for k, v in manifest.items() if Path(k).name == name)
        if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f"wrong checksum for {p}")
        return p

    def load(channel):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", wavfile.WavFileWarning)
            rate, x = wavfile.read(checked(channel))
        if x.ndim == 2 and x.shape[1] == 2 and np.array_equal(x[:, 0], x[:, 1]):
            x = x[:, 0]
        if rate != SR or x.ndim != 1:
            raise ValueError("unexpected recording format")
        return x.astype(float) / 2 ** (x.itemsize * 8 - 1) if x.dtype.kind == "i" else x

    # Retain wheels for auditing. No assumption on bend range; compare note timing only.
    perf = read_midi_performance(checked("midi"), capture_bends=True)
    return perf, load("directinput"), load("micamp")


def intervals(perf, raw, tag):
    notes = perf.notes
    picks = pick_onsets(raw, SR, [a.onset for a in notes])
    exclusions = Counter()
    for j in range(1, len(notes)):
        a, b = notes[j - 1 : j + 1]
        delta = b.onset - a.onset
        if min(a.offset - a.onset, b.offset - b.onset) < 0.16 or not 0.36 <= delta <= 0.65:
            exclusions["short_or_rest"] += 1
            continue
        if not all(0 <= n.pitch - OPEN[n.channel] <= 22 for n in (a, b)):
            exclusions["label"] += 1
            continue
        pick = picks[j]
        if pick.onset is None or not -0.012 <= b.onset - pick.onset <= 0.084:
            exclusions["onset"] += 1
            continue
        gap = b.onset - a.offset
        if gap > 0.112 or gap < -0.030 or (gap < 0 and a.channel != b.channel):
            exclusions["overlap_or_long_gap"] += 1
            continue
        yield dict(
            id=j,
            string=a.channel + 1,
            fret=a.pitch - OPEN[a.channel],
            pitch=a.pitch,
            step=b.pitch - a.pitch if a.channel == b.channel else None,
            time=pick.onset,
            lag=b.onset - pick.onset,
            gap=gap,
            interval=delta,
            gate=a.offset - a.onset,
            contrast=pick.contrast_db,
        )
    print(tag, "excluded", exclusions, flush=True)


def driven(x):
    return CAB.process(DRIVE.process(x, CTX), CTX)


def features(x):
    """dB relative to the preceding held level and final time below -6 dB."""
    y = sosfilt(HP, x[-240 * 48 :])
    z = y.reshape(-1, 48)
    smoothed = uniform_filter1d(np.mean(z**2, axis=1), 6)
    level = 10 * np.log10(np.maximum(1.0e-16, smoothed))
    reference = np.median(level[-154:-104])
    level = np.clip(level - reference, -48.0, 18.0)
    idx = np.flatnonzero(level[-125:-5] > -6.0)
    lead = int(125 - idx[-1]) if len(idx) else 125
    late = y[-30 * 48 : -5 * 48]
    p = abs(np.fft.rfft(late * np.hanning(len(late)), 2400)) ** 2
    bins = np.searchsorted(np.fft.rfftfreq(2400, 1 / SR), [65, 260, 620, 1500, 5000])
    bands = np.diff(np.r_[0, np.cumsum(p)][bins])
    energy = 10 * np.log10(np.maximum(bands / (2400 * len(late) * 0.1875), 1.0e-16)) - reference
    return dict(
        curve=level[-106:-5:4].tolist(),
        lead=lead,
        depth=float(-np.min(level[-50:-5])),
        approach=float(np.median(level[-25:-6])),
        bands=np.clip(energy, -60.0, 20.0).tolist(),
    )


def differences(ref, x):
    return {name: float(np.mean(np.abs(np.asarray(v) - x[name]))) for name, v in ref.items()}


def cut(wave, n, same_string):
    if n >= len(wave):
        return np.pad(wave, (0, n - len(wave)))
    result = wave[:n].copy()
    if same_string:
        result[-240:] *= np.linspace(1.0, 0.0, 240)
    return result


def variants(row, seed, shifts):
    pitch = row["pitch"]
    voice = Voice(440 * np.exp2((pitch - 69) / 12), pitch, row["gate"], 0.75, dict(string=row["string"]))
    wave = MODEL.voice(voice, CTX, np.random.default_rng(seed))
    n = CTX.samples(row["interval"])
    original = _gate(CTX.samples(voice.dur), len(wave), SR, MODEL.release)
    for shift in shifts:
        if shift == 0:
            label, y = "score", wave
        elif shift == "gesture":
            label = "gesture"
            y = return_motion(wave, voice, CTX, row["interval"], row["step"], 1.0, seed)
        else:
            label = f"early{shift}"
            env = _gate(CTX.samples(voice.dur - shift * 0.001), len(wave), SR, MODEL.release)
            y = wave * np.divide(env, original, out=np.zeros_like(env), where=original > 0)
        yield label, PICKUP.process(cut(y, n, row["step"] is not None), CTX)


def evaluate(folder, tag, key, seed, training, mode):
    perf, x, w = material(folder, tag, key)
    cabinet = Cabinet(model="practice" if tag == "P2" else "combo", room=0.0)
    offset = 43 if tag == "P2" else 37
    shifts = range(0, 51, 5) if training else (0, 20, mode, "gesture")
    output = []
    for row in intervals(perf, x, tag):
        k = CTX.samples(row["time"])
        raw = x[k - 12000 : k]
        mic = w[k + offset - 12000 : k + offset]
        target = {"di": features(raw)}
        if not training:
            target.update(mic=features(mic), pedal=features(driven(raw)))
        result = {}
        for name, y in variants(row, seed + row["id"], shifts):
            predicted = {"di": features(y)}
            if not training:
                predicted.update(mic=features(cabinet.process(y, CTX)), pedal=features(driven(y)))
            result[name] = {k: differences(target[k], val) for k, val in predicted.items()}
        output.append(dict(**row, key=key, tag=tag, target=target, errors=result))
        if len(output) % 100 == 0:
            print(key, len(output), flush=True)
    return output


def summary(rows):
    return {
        channel: {
            model: {
                k: round(float(np.mean([r["errors"][model][channel][k] for r in rows])), 4)
                for k in rows[0]["target"][channel]
            }
            for model in rows[0]["errors"]
        }
        for channel in rows[0]["target"]
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("group", choices=["fit", "dev", "test", "transfer"])
    p.add_argument("--shift", type=int, default=25)
    p.add_argument("--seed", type=int, default=912)
    args = p.parse_args()
    groups = json.loads((args.folder / "groups.json").read_text())
    rows = []
    for tag, key in groups[args.group]:
        rows.extend(evaluate(args.folder, tag, key, args.seed, args.group == "fit", args.shift))
    result = summary(rows)
    print(len(rows), result)
    (args.folder / f"pick-{args.group}-{args.seed}.json").write_text(
        json.dumps(dict(stats=result, rows=rows), allow_nan=False)
    )
