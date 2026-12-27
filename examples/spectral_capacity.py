"""Same-record capacity probe, not an instrument-generalization benchmark.

Run with a JSON list of cases containing id, path, sha256, pitch, f0_prior.
Only numeric profiles, generated audio and measurements are written to output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes import SpectralTone
from notes.ears import load, spectral_profile
from notes.ears.note_profile import profile_note
from notes.ears.spectral import analysis_band
from notes.engine import RenderContext, Voice, write_wav
from scipy.signal import stft


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x*x)))


def probe(cases: list[dict], output: Path, sr: int = 44100, knot_policy: str = 'fixed',
          measured_pitch: bool = False, noise_estimator: str = 'band_rms',
          cap_noise_energy: bool = False, demod_boundary: str = 'legacy') -> list[dict]:
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, case in enumerate(cases):
        path = Path(case['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
            raise ValueError(f"reference hash mismatch: {case['id']}")
        analysis_start = float(case.get('analysis_start', 0.))
        if not np.isfinite(analysis_start) or analysis_start < 0:
            raise ValueError('analysis_start must be finite and nonnegative')
        reference = load(path, sr=sr, start=analysis_start, end=analysis_start+4.).mean(0)
        cutoff = case.get('analysis_highpass_hz')
        reference = analysis_band(reference, sr, cutoff, case['f0_prior'])
        row = {'id': case['id'], 'family': case.get('family'), 'scope': 'same-record capacity'}
        row['analysis_start'] = analysis_start
        row['analysis_highpass_hz'] = cutoff
        try:
            profile = spectral_profile(reference, sr, case['f0_prior'], pitch=case['pitch'],
                                       knot_policy=knot_policy, noise_estimator=noise_estimator,
                                       cap_noise_energy=cap_noise_energy, demod_boundary=demod_boundary)
        except ValueError as error:
            row['analysis_rejected'] = str(error)
            rows.append(row)
            continue
        source = SpectralTone(profile=profile)
        params = {}
        if measured_pitch:
            tracked = profile_note(reference, sr, case['f0_prior'], harmonics=2,
                                   partial_mode='tracked', analysis_window=.12)
            valid = tracked.pitch_tracking_valid & np.isfinite(tracked.fundamental_hz)
            time = tracked.time+tracked.onset
            valid &= (time >= 0) & (time <= len(reference)/sr)
            support = time[valid]
            if len(support) < 3 or valid.mean() < .8 or np.max(np.diff(support)) > .15:
                row['pitch_control_rejected'] = 'insufficient continuous frequency support'
                rows.append(row)
                continue
            knots = np.linspace(support[0], support[-1], 128)
            cents = 12*np.log2(np.interp(knots, support, tracked.fundamental_hz[valid])/profile.reference_hz)
            params['pitch_points'] = list(zip(knots.tolist(), cents.tolist(), strict=True))
            row['pitch_control'] = {'points': 128, 'support_fraction': float(valid.mean()),
                                    'supported_seconds': [float(support[0]), float(support[-1])]}
        audio = source.voice(Voice(profile.reference_hz, case['pitch'], len(reference)/sr, .7, params),
                             RenderContext(sr, 60), np.random.default_rng(271))
        if not np.isfinite(audio).all():
            raise ValueError('nonfinite generated audio')
        stem = output/f'case-{index:02d}'
        stem.with_suffix('.profile.json').write_text(json.dumps(profile.to_dict(), indent=2)+'\n')
        stem.with_suffix('.controls.json').write_text(json.dumps(params, indent=2)+'\n')
        preview_gain = min(1., .89/max(float(abs(audio).max()), 1e-30))
        write_wav(stem.with_suffix('.wav'), np.stack([audio, audio])*preview_gain, sr, bits=24)
        row['preview_gain_db'] = float(20*np.log10(preview_gain))
        row['preview_peak_dbfs'] = float(20*np.log10(max(float(abs(audio).max())*preview_gain, 1e-30)))
        anchor = slice(round(.1*sr), round(.3*sr))
        audio = analysis_band(audio, sr, cutoff, case['f0_prior'])
        target = reference*.02/rms(reference[anchor])
        audio = audio*.02/rms(audio[anchor])
        row['windows'] = {}
        for name, a, b in [('attack', 0., .14), ('early', .14, .8), ('middle', .8, 1.6), ('late', 2., 3.)]:
            if len(reference) < round(b*sr):
                row['windows'][name] = None
                continue
            sl = slice(round(a*sr), round(b*sr))
            level = 20*np.log10(max(rms(target[sl])/.02, 1e-30))
            if level < -45:
                row['windows'][name] = {'reference_relative_db': float(level), 'supported': False}
                continue
            errors = []
            for size in [512, 2048]:
                r = abs(stft(target[sl], sr, nperseg=size, noverlap=size//2)[2])
                y = abs(stft(audio[sl], sr, nperseg=size, noverlap=size//2)[2])
                errors.append(float(np.linalg.norm(y-r)/max(np.linalg.norm(r), 1e-30)))
            row['windows'][name] = {'supported': True, 'spectral_convergence': float(np.mean(errors)),
                                    'RMS_error_db': float(20*np.log10(rms(audio[sl])/rms(target[sl])))}
            if measured_pitch:
                row['windows'][name]['pitch_extrapolated'] = bool(a < support[0] or b > support[-1])
        row['peak_dbfs'] = float(20*np.log10(max(abs(audio).max(), 1e-30)))
        rows.append(row)
        (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        print(json.dumps(row), flush=True)
    (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
    return rows


if __name__ == '__notes__':
    from notes import AcousticGuitar, Note, Rest, Song, Track

    original = AcousticGuitar()
    phrase = Note(57, 2., .7) + Rest(.45)
    direct = Track('acoustic', original)(phrase)
    tone = Song(direct, bpm=60, loudness=None).render().audio.mean(0)*np.sqrt(2.)
    profile = spectral_profile(tone[:88200], 44100, 220., pitch=57., normalize_rms=None,
                               noise_estimator='power_fit', cap_noise_energy=True)
    song = Song(direct, Track('partials', SpectralTone(profile=profile))(phrase),
                title='Acoustic A and its magnitude profile', bpm=60, loudness=-24.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--knot-policy', choices=['fixed', 'adaptive'], default='fixed')
    parser.add_argument('--measured-pitch', action='store_true')
    parser.add_argument('--noise-estimator', choices=['band_rms', 'power_fit'], default='band_rms')
    parser.add_argument('--cap-noise-energy', action='store_true')
    parser.add_argument('--demod-boundary', choices=['legacy', 'zero'], default='legacy')
    args = parser.parse_args()
    probe(json.loads(args.manifest.read_text(encoding='utf-8')), args.output,
          knot_policy=args.knot_policy, measured_pitch=args.measured_pitch, noise_estimator=args.noise_estimator,
          cap_noise_energy=args.cap_noise_energy, demod_boundary=args.demod_boundary)
