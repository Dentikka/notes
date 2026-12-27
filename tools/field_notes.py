"""Build the portable Field Notes mixer from 24-bit CLI masters and their scores.

Run with the directory containing kite_hill/, fault_line/ and pocket_change/
and the directory containing balanced.wav, in that order. With --set tickets
pass just the parent of moss/, stage/ and exit/. With --set crossings use
the parent of band/, kite/ and shift/. Requires notes[media].
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from notes.engine import read_wav
from notes.engine.loudness import lufs
from notes.engine.mixer import _render_track
from notes.ir import Score
from notes.performance import read_midi_performance
from scipy.signal import resample_poly

# Key, genre, metre, beat number and label of each section.
PROGRAM = {
    "pocket_change": (
        "Фанк",
        "4/4",
        [
            (0, "Ритм-секция"),
            (8, "Гитара"),
            (24, "Ответ клавиш"),
            (40, "Вдвое шире"),
            (56, "Слэп"),
            (64, "Реприза"),
            (80, "Кода"),
        ],
    ),
    "kite_hill": (
        "Фолк",
        "6/8",
        [
            (0, "Перебор"),
            (6, "Скрипка"),
            (30, "Виолончель"),
            (36, "Соло"),
            (42, "Подъём"),
            (54, "Реприза"),
            (78, "Кода"),
        ],
    ),
    "balanced": (
        "Неоклассика",
        "4/4",
        [
            (0, "Тема"),
            (16, "Вариация"),
            (32, "Октавой выше"),
            (40, "Дискант"),
            (48, "Вершина"),
            (56, "Спуск"),
            (64, "Кода"),
        ],
    ),
    "fault_line": (
        "Прогрессив-рок",
        "7/8",
        [(0, "Рифф"), (14, "Трио"), (28, "Томы"), (42, "Соло"), (56, "Бенды"), (70, "Реприза"), (84, "Кода")],
    ),
}


TICKETS = {
    "moss": (
        "Камерный фолк",
        "6/8",
        [
            (0, "Виолончель"),
            (12, "Скрипка"),
            (24, "Вариация"),
            (36, "Ответ"),
            (48, "Дуэт"),
            (72, "Реприза"),
            (84, "Кода"),
        ],
    ),
    "stage": (
        "Танго",
        "4/4",
        [(0, "Танго"), (16, "Акценты"), (32, "Кантилена"), (48, "Подъём"), (64, "Верхние ноты"), (80, "Кода")],
    ),
    "exit": (
        "Фанк-рок",
        "5/4",
        [(0, "Бас"), (5, "Ударные"), (10, "Рифф"), (40, "Соло"), (60, "Бенды"), (80, "Реприза"), (110, "В унисон")],
    ),
}


CROSSINGS = {
    "band": (
        "Свинг",
        "4/4",
        [(0, "Малый"), (8, "Трио"), (40, "Мост"), (56, "Соло"), (64, "Дробь"), (72, "Реприза"), (100, "Кода")],
    ),
    "kite": (
        "Фолк-вальс",
        "3/4",
        [(0, "Перебор"), (6, "Виолончель"), (30, "Скрипка"), (54, "Дуэт"), (66, "Ответ"), (78, "Тема"), (96, "Кода")],
    ),
    "shift": (
        "Прогрессив-рок",
        "5/4",
        [(0, "Рифф"), (5, "Томы"), (10, "Трио"), (40, "Соло"), (60, "Подъём"), (80, "Реприза"), (110, "Кода")],
    ),
}


def compress(buf, dest, sr, *, bits=16):
    """Encode and verify stereo FLAC. The 24-bit path uses left-aligned signed PCM."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y"]
    if bits not in (16, 24):
        raise ValueError("Expected 16 or 24 bit FLAC")
    if np.max(abs(buf)) >= 0.999:
        raise ValueError(f"Stem would clip: {dest}")
    if bits == 16:
        fmt, dtype, scale = "s16le", "<i2", 32768
        packed = np.rint(buf.T * scale).astype(dtype).tobytes()
    else:
        fmt, dtype, scale = "s32le", "<i4", 2**31
        packed = (np.rint(buf.T * 2**23) * 256).astype(dtype).tobytes()
    subprocess.run(
        [*command, "-f", fmt, "-ar", str(sr), "-ac", "2", "-i", "pipe:0", "-compression_level", "5", str(dest)],
        check=True,
        input=packed,
    )
    dec = subprocess.check_output([*command, "-i", str(dest), "-f", fmt, "pipe:1"])
    if packed != dec:
        raise ValueError(f"FLAC verification failed for {dest}")
    return np.frombuffer(dec, dtype).reshape(-1, 2).T / scale


def render(root, dest, name, *, bits=16, program=None):
    """Align the isolated inserts and effects returns with a master that did not need limiting."""
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root / (name + ".meta.json")).read_text(encoding="utf-8"))
    if meta["limiter_db"]:
        raise ValueError("This mixer only supports masters without limiter action")
    score = Score.from_json((root / (name + ".ir.json")).read_text(encoding="utf-8"))
    source = root / (name + ".wav")
    y, sr = read_wav(source)
    if sr != score.sample_rate or y.shape[0] != 2 or not np.isfinite(y).all():
        raise ValueError(f"Invalid stereo master {name}")
    if len(read_midi_performance(root / (name + ".mid")).notes) != len(score.events):
        raise ValueError(f"MIDI note count differs from score for {name}")
    genre, meter, sections = (PROGRAM if program is None else program)[name]
    tm = score.tempo_map()
    times = [tm.seconds(b) for b, _ in sections] + [score.duration_seconds()]
    if meter != "/".join(map(str, score.meter)) or times[0] != 0.0 or np.any(np.diff(times) <= 0):
        raise ValueError(f"Check section markers and meter for {name}")
    peak = float(20 * np.log10(abs(resample_poly(y, 4, 1, axis=-1)).max()))

    def levels(buf):
        return [
            round(max(-120.0, float(lufs(buf[:, round(sr * a) : round(sr * b)], sr))), 2)
            for a, b in zip(times, times[1:], strict=False)
        ]

    report = dict(
        name=name,
        title=meta["summary"].split(":")[0],
        seconds=y.shape[-1] / sr,
        notes=len(score.events),
        genre=genre,
        meter=meter,
        sections=[title for _, title in sections],
        revision=meta["notes_git"],
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        peak_4x=peak,
        loudness=meta["lufs"],
        times=times,
        levels=levels(y),
        parts={},
    )
    stems = {}
    mix = np.zeros_like(y)
    for track in score.tracks:
        # A solo needs no second synthesis pass.
        if len(score.tracks) == 1:
            buf = y.copy()
        else:
            offset, x, _ = _render_track(score, track.name)
            buf = np.zeros_like(y)
            stop = min(y.shape[1], offset + x.shape[1])
            buf[:, offset:stop] = x[:, : stop - offset]
            ramp = int(0.03 * sr)
            buf[:, -ramp:] *= np.linspace(1.0, 0.0, ramp)
        stems[track.name] = buf
        mix += buf
    # Master gain in the metadata is rounded to .01 dB. Recover the exact common factor.
    gain = float((y * mix).sum() / (mix * mix).sum())
    report["peak_error_float"] = float(abs(y - mix * gain).max())
    if not np.isfinite(gain) or report["peak_error_float"] > 3e-6:
        raise ValueError("Scores and audio do not match")
    joined = np.zeros_like(y)
    for key, buf in stems.items():
        if not key.isidentifier():
            raise ValueError("Invalid instrument key")
        buf *= gain
        joined += compress(buf, dest / (key + ".flac"), sr, bits=bits)
        cuts = np.linspace(0, buf.shape[1], 401, dtype=int)[:-1]
        peaks = np.maximum.reduceat(np.max(abs(buf), axis=0), cuts)
        shape = np.rint(255 * np.sqrt(peaks / max(1e-8, peaks.max()))).astype(int).tolist()
        report["parts"][key] = dict(levels=levels(buf), peaks=shape)
    error_key = f"peak_error_{bits}bit"
    report[error_key] = float(abs(y - joined).max())
    tolerance = 0.00007 if bits == 16 else report["peak_error_float"] + len(stems) * 2.0 ** (-24) + 1.0e-12
    if report[error_key] > tolerance:
        raise ValueError("FLAC sum outside tolerance")
    (dest / "levels.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for key, part in report["parts"].items():
        part["data"] = base64.b64encode((dest / (key + ".flac")).read_bytes()).decode("ascii")
    print(name, report["peak_4x"], report[error_key], report["levels"], flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("solo", type=Path, nargs="?")
    programs = {"original": PROGRAM, "tickets": TICKETS, "crossings": CROSSINGS}
    parser.add_argument("--set", choices=tuple(programs), default="original")
    parser.add_argument("--bits", type=int, choices=(16, 24), default=16)
    parser.add_argument("--workers", type=int, default=1, help="Number of pieces to synthesize concurrently")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use a positive number of workers")
    if (args.set == "original") != (args.solo is not None):
        parser.error("Pass the additional solo directory only for the original set")
    program = programs[args.set]
    jobs = [
        (args.solo if name == "balanced" else args.folder / name, args.folder / "parts" / name, name)
        for name in program
    ]
    if args.workers == 1:
        pieces = [render(*job, bits=args.bits, program=program) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            results = [pool.submit(render, *job, bits=args.bits, program=program) for job in jobs]
            pieces = [result.result() for result in results]
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(pieces, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    (args.folder / "field-notes.html").write_text(html.replace("/*RECORDS*/[]", data), encoding="utf-8")


if __name__ == "__main__":
    main()
