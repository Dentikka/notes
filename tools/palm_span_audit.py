"""Check palm timing on held frets in Guitar-TECHS P2 (CC BY 4.0).

https://zenodo.org/records/14963133. Uses the same isolated pluck boundaries
as string_stop_audit. Only the direct pickup informs the duration estimate.
The microphone recording and the driven chain are separate evaluations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import string_stop_audit as sa

from notes import Cabinet, SingleCoilGuitar
from notes.ears import palm_stop
from notes.engine import Voice
from notes.engine.coil import OPEN


def render(pitch, string, dur, seed, span):
    model = SingleCoilGuitar.nickel_neck(amplified=False, palm_timing="gate")
    params = dict(string=string, palm_mute=True)
    if span is not None:
        params["palm_span"] = span
    v = Voice(440.0 * np.exp2((pitch - 69) / 12.0), pitch, dur, 0.75, params)
    y = model.voice(v, sa.ca.CTX, np.random.default_rng(seed))
    full = np.pad(y[: sa.sr], (0, max(0, sa.sr - len(y))))
    return model.inserts()[0].process(full, sa.ca.CTX)


def driven(x):
    return sa.ca.CAB.process(sa.ca.DRIVE.process(x, sa.ca.CTX), sa.ca.CTX)


def audit(folder, split, seed, ear=None):
    root = folder.parent
    palm = root / "1227-coil-palm"
    neck = root / "1227-neck-response"
    raw, _, slots = sa.nk.read("mute", neck, palm)
    mic = sa.nb.amp("mute", neck, palm)
    cab = Cabinet(model="practice", room=0.0)
    out = []
    for slot, i, fret, _, gate, start in slots:
        if fret not in sa.ca.FRETS[split]:
            continue
        pitch = OPEN[i] + fret
        hz = 440 * np.exp2((pitch - 69) / 12.0)
        x = raw[start : start + sa.sr]
        ref = {"di": x, "mic": mic[start + 43 : start + 43 + sa.sr], "pedal": driven(x)}
        pick = palm_stop(x, sa.sr, pitch=pitch, string=i + 1)
        row = dict(
            slot=slot,
            string=i + 1,
            fret=fret,
            gate=gate,
            span=pick.span,
            tonal=pick.tonal_fraction,
            censored=pick.censored,
            reference=sa.measure(x, hz)[0].tolist(),
        )
        if ear:
            targets = {k: ear.embed_audio(z, sa.sr) for k, z in ref.items()}
        for name, span in [("score", None), ("physical", pick.span)]:
            dry = render(pitch, i + 1, gate, seed + slot, span)
            result = {}
            for ch, y in [("di", dry), ("mic", cab.process(dry, sa.ca.CTX)), ("pedal", driven(dry))]:
                stats = sa.compare(ref[ch], y, hz)
                if ear:
                    stats["mert"] = float(ear.embed_audio(y, sa.sr) @ targets[ch])
                result[ch] = stats
            row[name] = result
        out.append(row)
        if len(out) % 20 == 0:
            print(len(out), flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("split", choices=tuple(sa.ca.FRETS))
    parser.add_argument("--seed", type=int, default=551)
    parser.add_argument("--ear", type=Path)
    args = parser.parse_args()
    ear = None
    if args.ear:
        import torch

        from notes.ears.mert import MertEar

        torch.set_num_threads(2)
        ear = MertEar(args.ear, device="cpu")
    output = audit(args.folder, args.split, args.seed, ear)
    suffix = "-mert" if ear else ""
    (args.folder / f"palm-{args.split}-{args.seed}{suffix}.json").write_text(json.dumps(output, allow_nan=False))
    for channel in ["di", "mic", "pedal"]:
        keys = list(output[0]["score"][channel])
        print(channel, keys)
        for tag in ["score", "physical"]:
            print(tag, np.round([np.mean([r[tag][channel][k] for r in output]) for k in keys], 3))
