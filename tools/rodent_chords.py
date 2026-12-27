"""Paired sensitivity to tuning and string balance on isolated triads/sevenths.

Guitar-TECHS P1 (CC BY 4.0, https://zenodo.org/records/14963133).
Reuses the 144-chord combo_audit split. Both sides of each comparison
receive the same simulated pedal and combo. No wet hardware target here.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import combo_audit as ca
import numpy as np
from notes import Cabinet, PedalDrive, SingleCoilGuitar
from notes.engine.base import RenderContext, Voice
from notes.performance import read_midi_performance
from scipy.optimize import nnls
from scipy.signal import butter, sosfilt

SR = 48000
CTX = RenderContext(SR, 60.0)
model = SingleCoilGuitar.flatwound(amplified=False)
cab = Cabinet(model="combo", room=0.0)


def analyze(a):
    y = sosfilt(butter(3, [2500.0, 6000.0], fs=SR, btype="bandpass", output="sos"), a)
    m = np.sqrt((y[..., 9600:38400].reshape(-1, 600, 48) ** 2).mean(-1))
    v = (m - m.mean(-1, keepdims=True)) * np.hanning(600)
    spec = abs(np.fft.rfft(v)) ** 2
    hz = np.fft.rfftfreq(600, 0.001)
    bins = np.searchsorted(hz, np.arange(20.0, 161.0, 20.0))
    bins[-1] = np.searchsorted(hz, 160., side="right")
    b = np.add.reduceat(spec, bins, axis=1)[:, :-1] / (600 * m.mean(1, keepdims=True)) ** 2
    return np.column_stack([10 * np.log10(1.0e-9 + b.sum(1)), 10 * np.log10(1.0e-10 + b)])


def measure_chord(x, notes, seed=719):
    hz = np.array([440.0 * 2 ** ((r.pitch - 69) / 12) for r in notes])
    first = notes[0].onset
    start = max(0.0, first - 0.008)
    lo = round(start * SR)
    dry = x[lo : lo + round(0.85 * SR)]
    sig = dry[9600:36000]
    fft = abs(np.fft.rfft(np.hanning(len(sig)) * sig, 2 * SR))
    freqs = np.arange(len(fft)) * 0.5
    tuned = []
    for f in hz:
        ix = np.flatnonzero(abs(freqs - f) < 0.026 * f)
        k = ix[np.argmax(fft[ix])]
        tuned.append(freqs[k])

    def synth(h):
        result = []
        for j, r in enumerate(notes):
            t = round((r.onset - start) * SR)
            v = Voice(h[j], r.pitch, 0.85, 0.75, {"string": r.channel + 1})
            y = model.voice(v, CTX, np.random.default_rng(seed + 100 * r.pitch + j))
            result.append(np.pad(y[: len(dry) - t], (t, 0)))
        out = np.stack(result)
        for fx in model.inserts():
            out = fx.process(out, CTX)
        return out

    def balance(y, h):
        def power(b):
            w = b[..., 9600:36000]
            p = abs(np.fft.rfft(np.hanning(w.shape[-1]) * w, 2 * SR)) ** 2
            return np.stack([p[..., abs(freqs - f) < 5.0].sum(-1) for f in h], axis=-1)

        w = power(y)
        rhs = power(dry)
        gains = np.sqrt(np.maximum(nnls(w.T, rhs)[0], 1e-10))
        return np.clip(gains / np.sqrt(np.mean(gains**2)), 0.32, 2.1)

    z = synth(hz)
    u = synth(tuned)
    level = balance(u, tuned)
    return (
        dict(raw=dry, standard=z.sum(0), tuning=u.sum(0), balance=level @ z, both=level @ u),
        level,
        1200 * np.log2(tuned / hz),
    )


def distortion(x, pedal):
    fixed = x * (0.035 / np.sqrt(np.mean(x[: round(0.82 * SR)] ** 2)))
    return cab.process(pedal.process(fixed, CTX), CTX)


def score(signals, pedal):
    waves = [distortion(x, pedal) for x in signals.values()]
    m = analyze(np.stack(waves))
    h = np.array([ca.early(w) for w in waves])
    result = {}
    for i, k in enumerate(signals):
        v = m[i] - m[0]
        delta = h[i] - h[0]
        result[k] = [
            float(m[i, 0]),
            float(v[0]),
            float(abs(v[0])),
            float(abs(v[1:]).mean()),
            float(abs(delta[:, :20]).mean()),
            float(abs(delta[:, 20]).mean()),
        ]
    return result


def evaluate(root, dest):
    archive_path = root / "P1_chords.zip"
    with archive_path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != ca.DIGEST:
            raise ValueError("expected Guitar-TECHS P1_chords.zip")
    pedals = {
        "legacy": PedalDrive.preset("distortion"),
        "drive30": PedalDrive.rodent(0.3),
        "drive50": PedalDrive.rodent(0.5),
        "drive100": PedalDrive.rodent(1.0),
    }
    records = []
    with zipfile.ZipFile(archive_path) as archive:
        for name, subset in ca.catalog(archive, root):
            if subset != "test":
                continue
            notes = read_midi_performance(root / "midi" / f"midi_{name}.mid").notes
            x, _ = ca.pair(archive, name)
            for k, events in ca.grouped(notes, name, 4):
                signals, weights, cents = measure_chord(x, events)
                result = {label: score(signals, ped) for label, ped in pedals.items()}
                records.append(dict(name=name, slot=k, weights=weights.tolist(), cents=cents.tolist(), scores=result))
            print(name, len(records), flush=True)
    if len(records) != 144:
        raise ValueError("incomplete test set")
    fields = ["level", "bias", "absolute", "modulation_bands", "audio_bands", "edge"]
    (dest / "chord-check.json").write_text(json.dumps(dict(metrics=fields, records=records), allow_nan=False))
    for label in pedals:
        for mode in ("standard", "tuning", "balance", "both"):
            values = [r["scores"][label][mode] for r in records]
            print(label, mode, np.mean(values, axis=0).round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    evaluate(args.source, args.dest)
