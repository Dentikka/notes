"""Rate and peak pitch excursion of sustained, monophonic note windows."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, fftconvolve, find_peaks, sosfiltfilt

from notes.ears.transcribe import pitch_track


@dataclass(frozen=True)
class VibratoWindow:
    center: float
    rate_hz: float | None
    depth_cents: float | None
    support: float
    explained: float


@dataclass(frozen=True)
class VibratoCycles:
    count: int
    rate_hz: float
    depth_cents: float
    rate_change_hz: float
    relative_depth_change: float


@dataclass(frozen=True)
class PartialMotion:
    """Vibrato-band statistics of one partial on a held note."""

    relative_db: float
    slope_db: float
    spread_db: float
    correlation: float


def partial_motion(audio, sr, hz, *, count=12, min_rate=3.):
    """Measure harmonic level changes along a monophonic pitch contour.

    Slopes are dB per 10 cents. Track each harmonic by demodulation before
    measuring its envelope so motion across a fixed FFT bin is not mistaken
    for level variation. Return no estimates without clear vibrato.
    """
    if type(count) is not int or not 1 <= count <= 27:
        raise ValueError('count must be in 1..27')
    if measure_vibrato_cycles(audio, sr, hz, min_rate=min_rate) is None:
        return ()
    x = np.asarray(audio, dtype=float)
    hop = round(sr*.005)
    track = pitch_track(x, sr, .8*hz, 1.22*hz, hop=hop)
    cents = 1200*np.log2(track.f0/hz)
    good = np.isfinite(cents) & (abs(cents) < 100) & (track.level_db > track.level_db.max()-28)
    z = median_filter(np.interp(track.t, track.t[good], cents[good]), size=3, mode='nearest')
    t = np.arange(len(x))/sr
    phase = np.cumsum(np.exp2(np.interp(t, track.t, z)/1200.))*(2*np.pi*hz/sr)
    half = round(.025*sr)
    window = np.hanning(2*half+1)
    window /= window.sum()
    offsets = np.arange(half+1, len(x)-half-1, hop)
    keep = (offsets > sr*.25) & (offsets < len(x)-sr*.25)
    filt = butter(3, (min_rate, 9.), fs=sr/hop, btype='bandpass', output='sos')
    pitch = sosfiltfilt(filt, np.interp(t[offsets], track.t, z))[keep]
    energy = pitch @ pitch
    if energy < 1.e-10:
        return ()
    rows = []
    for h in range(1, count+1):
        if h*hz >= .46*sr:
            break
        mixed = x*np.exp(-1j*h*phase)
        amplitude = abs(fftconvolve(mixed, window, mode='same')[offsets])
        db = 20.*np.log10(amplitude + 1.e-12)
        band = sosfiltfilt(filt, db)[keep]
        cross = float(band @ pitch)
        corr = cross/max(1.e-12, np.linalg.norm(band)*np.sqrt(energy))
        rows.append((float(np.median(db[keep])), float(10.*cross/energy),
                     float(np.std(band)), float(np.clip(corr, -1., 1.))))
    peak = max(row[0] for row in rows)
    return tuple(PartialMotion(level-peak, slope, spread, corr) for level, slope, spread, corr in rows)


def fit_vibrato_colour(audio, sr, hz, *, count=12, min_rate=3.):
    """Estimate bounded slopes for vibrato_colour at the same written pitch.

    Ignore faint or poorly correlated partials. Shrink the estimate since
    the existing string and body already contribute to the observed motion.
    """
    measured = partial_motion(audio, sr, hz, count=count, min_rate=min_rate)
    if not measured:
        raise ValueError("no reliable vibrato cycles")
    return tuple(float(np.clip(.65*m.slope_db, -4., 4.))
                 if m.relative_db >= -35. and abs(m.correlation) >= .25 else 0. for m in measured)


def measure_vibrato_cycles(audio, sr, hz, *, min_rate=3.):
    """Median cycle rate, depth and absolute changes on an isolated sustain.

    The input must be a single held pitch, without lead-in or trailing
    rests. For very slow vibrato, use min_rate=1.6 on longer notes.
    Return None if fewer than four complete cycles survive. No
    measured phases or pitch contours are retained.
    """
    x = np.asarray(audio, dtype=float)
    if (isinstance(min_rate, (bool, np.bool_)) or not isinstance(min_rate, (float, int))
            or not 1.5 <= min_rate <= 4.):
        raise ValueError('min_rate must be between 1.5 and 4 Hz')
    if (x.ndim != 1 or not np.isfinite(x).all() or not isinstance(sr, int) or sr < 8000
            or not 50 <= hz <= sr/12 or len(x) < 1.4*sr):
        raise ValueError('expected a finite mono note with at least 1.4 s of sustain')
    hop = round(sr*.005)
    fps = sr/hop
    track = pitch_track(x, sr, .8*hz, 1.22*hz, hop=hop)
    cents = 1200*np.log2(track.f0/hz)
    good = np.isfinite(cents) & (abs(cents) < 100) & (track.level_db > track.level_db.max()-28)
    if np.mean(good) < .8:
        return None
    z = median_filter(np.interp(track.t, track.t[good], cents[good]), size=3, mode='nearest')
    band = sosfiltfilt(butter(3, (min_rate, 9.), btype='bandpass', fs=fps, output='sos'), z)
    peaks, _ = find_peaks(band, distance=round(.095*fps), prominence=3.5)
    pad = round(.14*fps)
    peaks = peaks[(peaks >= pad) & (peaks < len(band)-pad)]
    if len(peaks) < 5:
        return None
    left, top, right = band[peaks-1], band[peaks], band[peaks+1]
    offset = .5*(left-right)/(left+right-2.*top)
    rate = fps/np.diff(peaks+offset)
    depth = np.array([.25*(band[i]+band[j]-2.*np.min(band[i:j]))
                      for i, j in zip(peaks[:-1], peaks[1:], strict=True)])
    valid = (rate >= min_rate) & (rate <= 9.) & (depth >= 2.)
    adjacent = valid[:-1] & valid[1:]
    if valid.sum() < 4 or adjacent.sum() < 3:
        return None
    scale = np.median(depth[valid])
    return VibratoCycles(int(valid.sum()), float(np.median(rate[valid])), float(scale),
                         float(np.median(abs(np.diff(rate)[adjacent]))),
                         float(np.median(abs(np.diff(depth)[adjacent]))/scale))


def measure_vibrato(audio, sr, hz, *, start, end):
    """Estimate local vibrato in three windows without retaining phases.

    The supplied interval must be a single held pitch. Fit a separate linear
    drift and a sinusoid in each window. Exclude weak and unreliable fits from
    rate/depth comparisons. A null result need not mean a non-vibrato note.
    """
    x = np.asarray(audio, dtype=float)
    if (x.ndim != 1 or not np.isfinite(x).all() or not isinstance(sr, int) or sr < 8000
            or not np.isfinite((start, end, hz)).all() or not 50 <= hz <= sr/12
            or not 0 <= start < end <= len(x)/sr or end-start < 1.4):
        raise ValueError('expected a finite mono note with at least 1.4 s of sustain')
    track = pitch_track(x, sr, .8*hz, 1.22*hz, hop=round(sr*.005))
    cents = 1200*np.log2(track.f0/hz)
    good = np.isfinite(cents) & (abs(cents) < 100) & (track.level_db > track.level_db.max()-28)
    # Median smoothing on supported neighbours limits isolated YIN errors.
    if good.any():
        cents = median_filter(np.interp(track.t, track.t[good], cents[good]), size=3, mode='nearest')
    result = []
    for center in (.22, .50, .78):
        duration = end-start
        use = abs(track.t-(start+center*duration)) <= min(.38, .21*duration)
        support = float(np.mean(good[use]))
        if support < .8:
            result.append(VibratoWindow(center, None, None, support, 0.))
            continue
        time = track.t[use & good]
        time = time-time.mean()
        y = cents[use & good]
        drift = np.column_stack((np.ones_like(time), time))
        energy = np.sum((y-drift@np.linalg.lstsq(drift, y, rcond=None)[0])**2)
        best, rate, depth = np.inf, None, None
        for f in np.linspace(3., 9., 121):
            phase = 2*np.pi*f*time
            basis = np.column_stack((drift, np.cos(phase), np.sin(phase)))
            weights = np.linalg.lstsq(basis, y, rcond=None)[0]
            residual = np.sum((y-basis@weights)**2)
            if residual < best:
                best, rate, depth = residual, float(f), float(np.hypot(*weights[-2:]))
        explained = float(max(0., 1.-best/max(energy, 1e-12)))
        if explained < .55 or depth < 2.5 or rate in (3., 9.):
            rate, depth = None, None
        result.append(VibratoWindow(center, rate, depth, support, explained))
    return tuple(result)
