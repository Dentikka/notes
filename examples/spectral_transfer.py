"""Transfer frozen numeric profiles; adapt only supported global target frequency."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from notes import SpectralProfile, SpectralTone
from notes.ears import load
from notes.ears.note_profile import profile_note
from notes.ears.spectral import analysis_band
from notes.engine import RenderContext, Voice, build_instrument, write_wav
from notes.engine.dsp import filt
from notes.engine.effects.tone import _OVERSAMPLE, Drive
from scipy.signal import resample_poly, stft


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def insert_audio(effect, audio, ctx, drive_control='original'):
    """Optional tangent of Drive at zero, retaining its gain and linear filters.

    This diagnostic preserves the actual up/downsampling and lowpass; simply
    setting bass drive=0 would also remove the insert and confound that test.
    """
    if drive_control not in ('original', 'small_signal'):
        raise ValueError('drive_control must be original or small_signal')
    x = np.atleast_2d(audio)
    if drive_control == 'small_signal' and isinstance(effect, Drive):
        k = 1.+24.*effect.amount
        up = resample_poly(x, _OVERSAMPLE, 1, axis=-1)
        linear = resample_poly(k*up, 1, _OVERSAMPLE, axis=-1)[..., :x.shape[-1]]/np.tanh(k)
        wet = filt(linear, 'lowpass', effect.tone, ctx.sr)
        return ((1.-effect.mix)*x+effect.mix*wet).mean(0)
    return effect.process(x, ctx).mean(0)


def transfer(cases, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    sr = 44100
    rows = []
    for i, case in enumerate(cases):
        path = Path(case['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        profiles = {}
        for label, item in case['profiles'].items():
            raw = Path(item['path']).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == item['sha256']
            profiles[label] = SpectralProfile.from_dict(json.loads(raw))
            if 'other_path' in item:
                other = Path(item['other_path']).read_bytes()
                assert hashlib.sha256(other).hexdigest() == item['other_sha256']
                profiles[label] = profiles[label].interpolate(
                    SpectralProfile.from_dict(json.loads(other)), item['fraction'],
                    amplitude_policy=item.get('amplitude_policy', 'power'))
        start = case['analysis_start']
        prefix = load(path, sr=sr, start=start, end=start+.9).mean(0)
        cutoff = case.get('analysis_highpass_hz')
        prefix = analysis_band(prefix, sr, cutoff, case['f0_prior'])
        measured = profile_note(prefix, sr, case['f0_prior'], harmonics=2,
                                partial_mode='tracked', analysis_window=.12)
        if not measured.frequency_supported or abs(1200*np.log2(measured.f0/case['f0_prior'])) > 50:
            rows.append({'id': case['id'], 'rejected': 'target frequency unsupported'})
            continue
        # All profiles were loaded and frozen before full-reference evaluation.
        reference = load(path, sr=sr, start=start, end=start+4.).mean(0)
        reference = analysis_band(reference, sr, cutoff, case['f0_prior'])
        target = reference*.02/rms(reference[4410:13230])
        instruments = {label: SpectralTone(profile=profile) for label, profile in profiles.items()}
        instruments.update({label: build_instrument(spec) for label, spec in case.get('baselines', {}).items()})
        drive_control = case.get('drive_control', 'original')
        if drive_control not in ('original', 'small_signal'):
            raise ValueError('drive_control must be original or small_signal')
        for label, instrument in instruments.items():
            profile = profiles.get(label)
            velocity = .7 if profile is not None else case.get('velocity', .7)
            seed = case.get('seed', 271)
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError('seed must be a nonnegative integer')
            ctx = RenderContext(sr, 60)
            audio = instrument.voice(
                Voice(measured.f0, case['pitch'], len(reference)/sr, velocity, {}),
                ctx, np.random.default_rng(seed))
            for effect in instrument.inserts():
                audio = insert_audio(effect, audio, ctx, drive_control)
            audio *= .02/rms(audio[4410:13230])
            preview_gain = min(1., .89/max(float(abs(audio).max()), 1e-30))
            write_wav(output/f'case-{i:02d}-{label}.wav', np.stack([audio, audio])*preview_gain, sr, bits=24)
            row = {'id': case['id'], 'profile': label, 'target_hz': float(measured.f0),
                   'source_pitch': profile.pitch if profile is not None else None,
                   'target_pitch': case['pitch'], 'velocity': velocity, 'seed': seed,
                   'preview_gain_db': float(20*np.log10(preview_gain)), 'windows': {}}
            row['analysis_highpass_hz'] = cutoff
            row['drive_control'] = drive_control
            row['preview_is_analysis_filtered'] = False
            if cutoff is not None:
                audio = analysis_band(audio, sr, cutoff, case['f0_prior'])
                audio *= .02/rms(audio[4410:13230])
            for name, a, b in [('attack', 0., .14), ('early', .14, .8), ('late', 2., 3.)]:
                sl = slice(round(a*sr), round(b*sr))
                if len(reference) < sl.stop or rms(target[sl]) < .02*10**(-45/20):
                    row['windows'][name] = None
                    continue
                errors = []
                for size in [512, 2048]:
                    r = abs(stft(target[sl], sr, nperseg=size, noverlap=size//2)[2])
                    y = abs(stft(audio[sl], sr, nperseg=size, noverlap=size//2)[2])
                    errors.append(float(np.linalg.norm(y-r)/np.linalg.norm(r)))
                row['windows'][name] = {'SC': float(np.mean(errors)),
                                        'RMS_error_db': float(20*np.log10(rms(audio[sl])/rms(target[sl])))}
            rows.append(row)
            (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
            print(json.dumps(row), flush=True)
    (output/'scores.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__notes__':
    from notes import Note, Rest, Song, Track, cat
    from notes.ears import spectral_profile
    from notes.engine.instruments import AcousticGuitar

    steel = AcousticGuitar()
    direct = Track('steel', steel)
    tone = Song(direct(Note(57, 2., .7)), bpm=60, loudness=None).render().audio.mean(0)*np.sqrt(2.)
    profile = spectral_profile(tone[:88200], 44100, 220., pitch=57., normalize_rms=None,
                               noise_estimator='power_fit', cap_noise_energy=True)
    phrase = cat(*(Note(p, 1.1, .7) for p in (57, 62, 69))) + Rest(.5)
    song = Song(direct(phrase), Track('transposed profile', SpectralTone(profile=profile))(phrase),
                title='Moving one profile across an octave', bpm=78, loudness=-24.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    transfer(json.loads(args.manifest.read_text()), args.output)
