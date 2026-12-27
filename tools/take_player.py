"""Build a self-contained, sample-synchronous comparison of level-matched notes CLI takes.

Supply --take LABEL WAV at least twice, plus --track NAME and --out HTML.
Optional --cue LABEL BEAT markers use the common score clock. Use --also-track
to allow solo parts of the first take on the same timeline. Needs notes[media].
"""

from __future__ import annotations

import argparse
import base64
import json
import tempfile
from pathlib import Path

import numpy as np
from notes.engine import read_wav
from notes.engine.loudness import lufs
from notes.ir import Score


def _sweep_key(events):
    """Keep chord start, string order, note-offs and all unmarked times exact.

    Only explicitly named sweeps may vary their internal contact times.
    A group cannot be reused for a second stroke or a separate melody.
    """
    groups = {}
    for e in events:
        group = e.param("strum_group")
        if group is not None:
            if not isinstance(group, str) or not group:
                raise ValueError("Invalid strum_group")
            groups.setdefault(group, []).append(e)
    starts = {}
    for group, notes in groups.items():
        wires = [n.param("string") for n in notes]
        if not 2 <= len(notes) <= 6 or not all(type(w) is int and 1 <= w <= 6 for w in wires):
            raise ValueError("Expected a sweep across numbered strings")
        if wires not in (sorted(set(wires)), sorted(set(wires), reverse=True)):
            raise ValueError("Inconsistent sweep order")
        if len({n.end for n in notes}) != 1 or notes[-1].time - notes[0].time > .25:
            raise ValueError("Expected one compact sweep with a common end")
        starts[group] = notes[0].time
    keyed = []
    for e in events:
        group = e.param("strum_group")
        keyed.append((starts.get(group, e.time), e.end, e.pitch, e.vel, group, e.param("string")))
    return tuple(keyed)


def fingerprint(score, track, *, sweeps=False):
    part = tuple(score.events_of(track))
    events = _sweep_key(part) if sweeps else tuple((e.time, e.dur, e.pitch, e.vel) for e in part)
    if not events:
        raise ValueError(f"No notes for {track}")
    return score.tempo, score.meter, score.sample_rate, score.a4, events


def matched_tracks(score, tracks, reference=None, *, sweeps=False):
    """The first take must contain the full ensemble. Later takes may isolate a part."""
    present = {t.name for t in score.tracks}
    if len(set(tracks)) != len(tracks):
        raise ValueError("Duplicate comparison track")
    keys = {name: fingerprint(score, name, sweeps=sweeps) for name in tracks if name in present}
    if not keys or (reference is None and len(keys) != len(tracks)):
        raise ValueError("Missing comparison tracks")
    if reference is not None and any(reference.get(name) != value for name, value in keys.items()):
        raise ValueError("Different performance")
    return keys


def assemble(takes, track, cues, *, workdir=".", also=(), sweeps=False):
    from field_notes import compress

    if not 2 <= len(takes) <= 9:
        raise ValueError("Provide two to nine takes")
    rows = []
    levels = []
    times = []
    reference = None
    with tempfile.TemporaryDirectory(dir=workdir) as work:
        for index, (label, file) in enumerate(takes):
            path = Path(file)
            s = Score.from_json(path.with_suffix(".ir.json").read_text(encoding="utf-8"))
            try:
                keys = matched_tracks(s, (track, *also), reference, sweeps=sweeps)
            except ValueError as exc:
                raise ValueError(f"{exc} in {path.name}") from exc
            if index == 0:
                reference = keys
                title = s.title or track
                mapping = s.tempo_map()
                for name, beat in cues:
                    when = mapping.seconds(float(beat))
                    if not 0 <= when < s.duration_seconds():
                        raise ValueError(f"Invalid cue {name}")
                    times.append([name, when])
            y, sr = read_wav(path)
            if sr != s.sample_rate or y.shape[0] != 2 or not np.isfinite(y).all():
                raise ValueError(f"Invalid stereo master {path.name}")
            level = float(lufs(y, sr))
            if not np.isfinite(level):
                raise ValueError("Silent take")
            levels.append(level)
            target = Path(work) / "audio.flac"
            decoded = compress(y, target, sr)
            if np.max(abs(decoded - y)) > 1.0 / 65536 + 1e-8:
                raise ValueError("FLAC quantization error")
            bins = np.linspace(0, y.shape[1], 501, dtype=int)[:-1]
            peaks = np.maximum.reduceat(np.max(abs(y), axis=0), bins)
            rows.append(
                dict(
                    label=label,
                    level=round(level, 2),
                    duration=len(y[0]) / sr,
                    wave=np.rint(200 * np.sqrt(peaks / peaks.max())).astype(int).tolist(),
                    data=base64.b64encode(target.read_bytes()).decode("ascii"),
                )
            )
    if max(levels) - min(levels) > 0.3:
        raise ValueError("Match take loudness to within 0.3 LU before comparing")
    return dict(title=title, rate=sr, rows=rows, cues=times, notes=sum(len(key[-1]) for key in reference.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--take", action="append", nargs=2, required=True, metavar=("LABEL", "WAV"))
    parser.add_argument("--track", required=True)
    parser.add_argument("--also-track", action="append", default=[], metavar="NAME")
    parser.add_argument("--cue", action="append", nargs=2, default=[], metavar=("LABEL", "BEAT"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sweeps", action="store_true", help="allow internal timing changes in marked guitar sweeps")
    args = parser.parse_args()
    record = assemble(args.take, args.track, args.cue, workdir=args.out.parent,
                      also=args.also_track, sweeps=args.sweeps)
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(record, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    args.out.write_text(html.replace("/*TAKES*/null", data), encoding="utf-8")
    print(record["title"], record["notes"], [(r["label"], r["level"]) for r in record["rows"]])


if __name__ == "__main__":
    main()
