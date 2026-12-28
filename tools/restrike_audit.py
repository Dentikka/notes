"""Paired MAPS piano restrike audit, no reference audio in the renderer.

Place isolated exercises in ENSTDkCl/ISOL and ENSTDkAm/ISOL. Flattened
directories with per-group hash indexes are supported too. Use --trills
for a separate transfer experiment on TR1 and TR2. Only plays MIDI
key timings, velocities and pedal controls belonging to each exercise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from key_lift_audit import SPLIT, SR, power, repeat_levels, voice
from notes import Piano
from notes.engine import RenderContext, key_return
from notes.engine.dampers import damper_motions, render_graded
from notes.engine.restrike import PianoVoice, strikes
from notes.performance import read_midi_performance
from scipy.io import wavfile

CLOCK = SimpleNamespace(seconds=float)
CTX = RenderContext(SR, 60.0)
TRIALS = {"independent": (0.0, 0.0), "contact": (1.0, 0.0), "prepared": (0.0, 1.0), "both": (1.0, 1.0)}
BANDS = (40, 92, 155, 255, 410, 660, 1050, 1600, 2400, 3500, 5100, 7400, 10800)


def cases(root, split, trills):
    for mic in ("Cl", "Am"):
        for group in ("TR1", "TR2") if trills else ("RE",):
            directory = root / ("ENSTDk" + mic) / group
            if not directory.is_dir():
                directory = directory.parent / "ISOL" / group
            index = directory / "index.json"
            hashes = json.loads(index.read_text()) if index.exists() else {}
            files = sorted(directory.glob("MAPS_ISOL_" + group + "_*.mid"))
            if not files or (hashes and len(files) * 2 != len(hashes)):
                raise ValueError(f"Check reference set at {directory}")
            for f in files:
                seq = read_midi_performance(f)
                key = seq.notes[0].pitch
                if split != "all" and key % 5 not in SPLIT[split]:
                    continue
                interval = {"RE": 0, "TR1": 1, "TR2": 2}[group]
                expected = [key, key + interval] * 15 if trills else [key] * 15
                if [n.pitch for n in seq.notes] != expected:
                    raise ValueError(f"Unexpected exercise in {f}")
                wav = f.with_suffix(".wav")
                if hashes:
                    for p in (wav, f):
                        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes[p.name]["sha256"]:
                            raise ValueError(p)
                yield mic, group, wav, seq


def render(seq, contact, prepared, *, reset=0.):
    """Render the analysis prefix. Keep the same unison, losses, seed and gate."""
    instrument = Piano.grand(
        register_model="balanced", damper_model="graded", restrike=contact, repetition_damping=prepared, key_return=1.0,
        hammer_reset=reset,
    )
    events = [SimpleNamespace(pitch=n.pitch, time=n.onset, end=n.key_offset, vel=n.velocity / 127.0) for n in seq.notes]
    points = [(c.time, c.value / 127.0) for c in seq.controls if c.number == 64]
    motion = damper_motions(events, points, CLOCK, instrument.release_time())
    plan = strikes(events, CLOCK, SR, contact, prepared, reset)
    end = events[-1].end + 0.16
    y = np.zeros(round(end * SR))
    for j, n in enumerate(seq.notes):
        idx = round(n.onset * SR)
        v = voice(n, motion.get(j, ()) if n.pitch < 89 else ((0.0, 1.0),))
        if j in plan:
            v = PianoVoice(**vars(v), strike=plan[j])
        rng = np.random.default_rng(4201 + j)
        part = render_graded(instrument._render_key, v, CTX, rng, limit=end - n.key_offset, release=instrument.release)
        part = key_return.add_return(part, v, CTX, rng, instrument.level)
        y[idx : idx + len(part)] += part[: len(y) - idx]
    if not np.all(np.isfinite(y)):
        raise ArithmeticError("nonfinite signal")
    return y[None, :]


def observations(x, seq, step):
    """Matched clocks for all variants, including missed attacks and low velocities."""
    if step == 1:
        levels, gaps = repeat_levels(x, seq)
    else:
        f = voice(seq.notes[0]).freq
        z = power(x, max(0.78 * f, 21.0), min(9600.0, 4.5 * f), 0.007)
        on = np.array([round(n.onset * SR) for n in seq.notes])
        widths = np.diff(on, append=on[-1] + round(0.05 * SR))
        # Keep each attack window inside the current stroke of an accelerating trill.
        peaks = np.array(
            [
                np.median(z[i + round(0.008 * SR) : i + min(round(0.037 * SR), round(w * 0.8))])
                for i, w in zip(on, widths, strict=True)
            ]
        )
        before = np.array([np.median(z[i - 750 : i - 176]) for i in on])
        levels = peaks[step:] - np.tile(peaks[:step], len(on) // step - 1)
        gaps = np.minimum(45.0, peaks[step:] - before[step:])
    # Contrast across successive strikes on the same string, expressed
    # as a change of spectral shape relative to that strike's total level.
    spectra = []
    for i, n in enumerate(seq.notes):
        start = round(n.onset * SR)
        count = round(SR * min(0.060, 0.92 * (seq.notes[i + 1].onset - n.onset) if i + 1 < len(seq.notes) else 0.06))
        window = x[:, start : start + count] * np.hanning(count)
        p = np.mean(abs(np.fft.rfft(window, n=4096, axis=-1)) ** 2, axis=0)
        edges = np.searchsorted(np.fft.rfftfreq(4096, 1 / SR), BANDS)
        weights = np.add.reduceat(p, edges)[:-1]
        spectra.append(10 * np.log10(np.maximum(10 ** (-42.0 / 10.0), weights / max(weights.sum(), 1.0e-16))))
    spec = np.array(spectra)
    change = np.abs(spec[step:] - spec[:-step]).mean(1)
    return dict(level=levels, gap=gaps, colour=change)


def measure(job):
    mic, group, wav, seq = job
    rate, x = wavfile.read(wav)
    if rate != SR or x.ndim != 2 or x.dtype != np.int16:
        raise ValueError(wav)
    step = 1 if group == "RE" else 2
    n = seq.notes[0]
    target = observations(x.astype(float).T / 32768.0, seq, step)
    pedal = any(c.number == 64 and c.value >= 64 for c in seq.controls)
    # Earlier contact cannot change an undamped key, a fully held pedal
    # or the lightest touches. Double-check pedal changes on every release.
    free = all(e.pitch >= 89 or e.offset > e.key_offset + 0.0001 or e.velocity <= 27 for e in seq.notes[:-step])
    row = dict(
        mic=mic,
        group=group,
        name=wav.stem,
        key=n.pitch,
        velocity=n.velocity,
        pedal=pedal,
        measured={k: v.tolist() for k, v in target.items()},
    )
    cache = {}
    for label, (contact, prep) in TRIALS.items():
        ident = (contact, 0.0 if free else prep)
        if ident not in cache:
            y = render(seq, contact, prep)
            cache[ident] = observations(y, seq, step)
        row[label] = {k: v.tolist() for k, v in cache[ident].items()}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--split", choices=(*SPLIT, "all"), default="test")
    parser.add_argument("--trills", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    items = list(cases(a.folder, a.split, a.trills))
    if not items:
        raise ValueError("No matching exercises")
    print(len(items), "exercises", flush=True)
    # Write after each case so measurements remain readable while a batch runs.
    with ProcessPoolExecutor(a.workers) as pool, a.out.open("w", encoding="utf-8") as output:
        for i, row in enumerate(pool.map(measure, items), 1):
            output.write(json.dumps(row, allow_nan=False) + "\n")
            output.flush()
            if i % 10 == 0 or i == len(items):
                print(i, len(items), flush=True)


if __name__ == "__main__":
    main()
