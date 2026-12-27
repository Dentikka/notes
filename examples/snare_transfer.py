"""Compare three procedural snares on aligned 350 ms isolated hits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes import RockKit
from notes.ears import MertEar, load
from notes.engine import RenderContext, Voice
from scipy.signal import butter, sosfilt, stft

SR = 44100
KITS = {'original': RockKit(), 'damped': RockKit(damped_snare=True),
        'resonant': RockKit(resonant_snare=True)}
EDGES = [0, .025, .08, .18, .35]


def align(x):
    """Keep the original time scale and reject short hits instead of padding."""
    if not len(x) or not np.isfinite(x).all() or abs(x).max() < 1e-8:
        raise ValueError('invalid audio or silence')
    start = int(np.flatnonzero(abs(x) > .05*abs(x).max())[0])
    hit = x[start:start+round(SR*EDGES[-1])]
    if len(hit) != round(SR*EDGES[-1]):
        raise ValueError('shorter than the common 350 ms window')
    return hit / np.sqrt(np.mean(hit[:round(.025*SR)]**2)), start


def features(x, ear):
    y, start = align(x)
    spectra = [abs(stft(y, SR, nperseg=n)[2]) for n in (256, 1024, 4096)]
    levels = []
    for lo, hi in [(100, 350), (350, 1500), (1500, 5000), (5000, 14000)]:
        band = sosfilt(butter(3, [lo, hi], fs=SR, btype='bandpass', output='sos'), y)
        levels.append([10*np.log10(1e-14+np.mean(band[round(a*SR):round(b*SR)]**2))
                       for a, b in zip(EDGES[:-1], EDGES[1:], strict=True)])
    return start, spectra, np.array(levels), ear.embed_audio(y, SR)


def unique_hits(cases):
    """Keep the first occurrence of each decoded mono evaluation window."""
    seen = {}
    for case in cases:
        path = Path(case['file'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
            raise ValueError(f'wrong reference hash for {path.name}')
        audio = load(path, sr=SR).mean(0)
        hit, _ = align(audio)
        digest = hashlib.sha256(hit.tobytes()).hexdigest()
        if digest in seen:
            print(f'Skipping {path.name}, same normalized audio as {seen[digest]}', flush=True)
            continue
        seen[digest] = path.name
        yield case, audio


def audit(cases, output, ear, kits=None):
    kits = KITS if kits is None else kits
    rows = []
    cache = {}
    for case, audio in unique_hits(cases):
        path = Path(case['file'])
        start, spectra, levels, embedding = features(audio, ear)
        voice = Voice(146., 38., .1, case['velocity'], {})
        for seed in [17, 19, 271]:
            for name, kit in kits.items():
                key = (name, seed, voice.vel)
                if key not in cache:
                    x = kit.voice(voice, RenderContext(SR, 60), np.random.default_rng(seed))
                    cache[key] = features(x, ear)
                offset, spec, db, vector = cache[key]
                sc = [np.linalg.norm(a-b)/np.linalg.norm(a) for a, b in zip(spectra, spec, strict=True)]
                rows.append(dict(file=path.name, seed=seed, kit=name, reference_start=start, start=offset,
                                 sc=float(np.mean(sc)), mae=float(np.mean(abs(db-levels))),
                                 mert=float(embedding@vector), error_db=(db-levels).tolist()))
        output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(path.name, flush=True)


if __name__ == '__notes__':
    from notes import Song, Track, cat, steps

    hits = steps(snare='X..x..x. X.x...xx')
    song = Song(cat(*(Track(name, kit)(hits) for name, kit in KITS.items())),
                title='Snare comparison', bpm=94, seed=17, loudness=-22.)


if __name__ == '__main__':
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ['manifest', 'output', 'checkpoint']:
        parser.add_argument(arg, type=Path)
    parser.add_argument('--kits', type=Path, help='JSON mapping of labels to RockKit constructor arguments')
    args = parser.parse_args()
    torch.set_num_threads(2)
    kits = None
    if args.kits:
        kits = {name: RockKit(**spec) for name, spec in json.loads(args.kits.read_text()).items()}
        if not kits:
            parser.error('expected at least one kit')
    audit(json.loads(args.manifest.read_text()), args.output, MertEar(args.checkpoint), kits)
