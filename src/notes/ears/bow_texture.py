"""Motion of a sustained, isolated bowed note on a known MIDI pitch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly


@dataclass(frozen=True)
class BowTexture:
    """Measurements on the centre second of a stroke.

    Each motion triple is standard deviation, median absolute change over
    20 ms, and median absolute change over 120 ms. Levels use dB, pitch
    uses cents. Partial motion is relative to simultaneous total power.
    Missing lines and unresolvable bands are represented by None.
    """

    rms_db: float
    crest_db: float
    offset_cents: float
    pitch: tuple[float, ...]
    level: tuple[float, ...]
    brightness: tuple[float, ...]
    partials_db: tuple[float, ...]
    movement_db: tuple[float | None, ...]
    friction_db: tuple[float | None, ...]
    spectrum_db: tuple[float, ...]
    crest_motion: tuple[float, ...]


def power(x):
    return 10 * np.log10(np.maximum(1.0e-20, x))


def measure_bow_texture(audio, sr, key):
    """Measure a monophonic held note, without a pitch or volume correction.

    Pass a steady region at least one second long. It may have vibrato,
    which contributes to the measured motion. For a measure of the bow
    alone, select a region played without intentional pitch modulation.
    Friction includes leakage, room noise and all other energy between
    harmonics. It cannot isolate the hairs of the bow.
    """
    if isinstance(sr, (bool, np.bool_)) or not isinstance(sr, (int, np.integer)) or not 22050 <= sr <= 384000:
        raise ValueError("expected an integer sample rate in 22050..384000")
    if (
        isinstance(key, (bool, np.bool_))
        or not isinstance(key, (int, float, np.integer, np.floating))
        or not 36 <= key <= 105
    ):
        raise ValueError("key must be a MIDI pitch in 36..105")
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < sr or not np.isfinite(x).all():
        raise ValueError("expected at least one second of finite mono audio")
    center = (len(x) - sr) // 2
    x = x[center : center + sr]
    peak_level = np.max(np.abs(x))
    if peak_level < 1.0e-12:
        raise ValueError("silent note")
    x = x / peak_level
    rate = 24000
    if rate != sr:
        x = resample_poly(x, rate, int(sr))

    nominal = 440.0 * np.exp2((key - 69) / 12.0)
    n = 2 * round(rate * 0.042)
    hop = round(rate * 0.005)
    nfft = 1 << int(np.ceil(np.log2(n * 2)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    win = np.hanning(n)
    spectrum = abs(np.fft.rfft(frames * win, nfft, axis=1)) ** 2
    delta = rate / nfft
    rel = np.arange(1, min(11, int(9400.0 / nominal) + 1))
    # Search close to nominal. Refine independent peaks in the first few partials.
    candidates = nominal * np.exp2(np.arange(-100, 101, 2.0) / 1200.0)
    bins = np.rint(candidates[:, None] * rel / delta).astype(int)
    ix = (spectrum[:, bins] ** 0.45).sum(2).argmax(1)
    centers = candidates[ix, None] * rel
    grid = np.arange(len(frames))[:, None]
    near = np.rint(centers / delta).astype(int)
    weights = np.where(centers < 0.43 * rate, spectrum[grid, near] ** 0.55, 0.0)
    tip = np.stack([spectrum[grid, near + i] for i in [-2, -1, 0, 1, 2]], -1)
    tipix = near + np.argmax(tip, axis=-1) - 2
    a, b, c = [power(spectrum[grid, tipix + i]) for i in [-1, 0, 1]]
    peak = delta * (tipix + np.clip(0.5 * (a - c) / np.minimum(a + c - 2 * b, -1.0e-10), -0.5, 0.5))
    # Reject unrelated peaks that occasionally jump to a different partial.
    freq = peak / rel
    reliable = abs(freq - candidates[ix, None]) < np.maximum(2.0, 0.018 * nominal)
    w = weights * reliable
    pitch = (freq * w).sum(1) / np.maximum(1.0e-20, w.sum(1))
    pitch = np.where(w.sum(1) > 1.0e-14, pitch, candidates[ix])
    cents = 1200 * np.log2(pitch / nominal)
    h = np.arange(1, min(37, int(8900.0 / nominal) + 1))
    f = pitch[:, None] * h
    radius = np.minimum(0.33 * pitch[:, None], np.maximum(29.0, f * 0.009))
    left = np.maximum(0, np.rint((f - radius) / delta).astype(int))
    right = np.minimum(spectrum.shape[1], 1 + np.rint((f + radius) / delta).astype(int))
    pool = np.pad(np.cumsum(spectrum, axis=1), ((0, 0), (1, 0)))
    total = pool[:, -1]
    if not np.all(total > 1.0e-11):
        raise ValueError("need a continuous tone in the measurement window")
    amp = power((pool[grid, right] - pool[grid, left]) / total[:, None])
    rms = power(np.mean((frames * win) ** 2, axis=1) / np.mean(win**2))
    crest = power(np.max(frames**2, axis=-1) / np.mean(frames**2, axis=-1))
    edges = np.array([80.0, 160.0, 315.0, 630.0, 1250.0, 2500.0, 5000.0, 9000.0])
    band = np.diff(pool[:, np.rint(edges / delta).astype(int)], axis=-1)
    colour = power(band / total[:, None])
    energy = power((band[:, 5:]).sum(-1) / total)
    fft = np.arange(spectrum.shape[1]) * delta
    gap = abs(fft[None, :] - np.maximum(1, np.rint(fft[None, :] / pitch[:, None])) * pitch[:, None]) > np.minimum(
        0.41 * pitch[:, None], np.maximum(34.0, 0.011 * fft[None, :])
    )
    noise = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        ok = (fft >= lo) & (fft < hi)
        active = gap[:, ok]
        p = (spectrum[:, ok] * active).sum(1)
        nbin = active.sum(1)
        valid = nbin > 2
        noise.append(
            np.median(power((p * ok.sum() / np.maximum(nbin, 1) / total)[valid]))
            if np.sum(valid) >= len(valid) // 2
            else np.nan
        )

    def motion(y):
        return np.array(
            [np.std(y, axis=0), np.median(abs(y[4:] - y[:-4]), axis=0), np.median(abs(y[24:] - y[:-24]), axis=0)]
        )

    med = np.median(amp, axis=0)
    if np.max(med) < -16.0 or np.mean((ix == 0) | (ix == len(candidates) - 1)) > 0.2:
        raise ValueError("insufficient pitch support near the supplied key")

    def triple(y):
        return tuple(float(x) for x in motion(y))

    def finite(values):
        return tuple(float(x) if np.isfinite(x) else None for x in values)

    moves = motion(amp)[0]
    moves[med < -42.0] = np.nan
    return BowTexture(
        float(np.median(rms) + 20 * np.log10(peak_level)),
        float(np.median(crest)),
        float(np.median(cents)),
        triple(cents),
        triple(rms),
        triple(energy),
        tuple(np.asarray(med, dtype=float).tolist()),
        finite(moves),
        finite(noise),
        tuple(np.median(colour, axis=0).tolist()),
        triple(crest),
    )
