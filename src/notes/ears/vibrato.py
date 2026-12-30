"""Rate and peak pitch excursion of sustained, monophonic note windows."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import butter, fftconvolve, find_peaks, resample_poly, sosfiltfilt

from notes.ears.transcribe import pitch_track
from notes.engine.base import RenderContext, Voice
from notes.engine.bow_phrase import bow_response
from notes.engine.finger import FingerHand, FingerStyle
from notes.engine.instruments.orchestral import Cello, Violin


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

    @property
    def residual_db(self) -> float:
        """Estimate level spread left after removing linear pitch coupling."""
        return self.spread_db * max(0., 1. - self.correlation**2)**.5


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
    return _tracked_partials(audio, sr, hz, count, min_rate)


def steady_levels(audio, sr, hz, *, count=12):
    """Relative harmonic levels in dB, without requiring vibrato cycles."""
    x = np.asarray(audio, dtype=float)
    if type(count) is not int or not 1 <= count <= 27:
        raise ValueError('count must be in 1..27')
    if (type(sr) is not int or sr < 8000 or not 50 <= hz <= sr/12 or x.ndim != 1
            or len(x) < .8*sr or not np.isfinite(x).all() or not np.any(x)):
        raise ValueError('expected a finite mono note with at least 0.8 s of sustain')
    return _tracked_partials(x, sr, hz, count, None)


def _tracked_partials(audio, sr, hz, count, min_rate):
    x = np.asarray(audio, dtype=float)
    hop = round(sr*.005)
    # At short periods YIN can miss a strong overtone between integer lags.
    # Refine only failed steady pitch estimates, never the measured spectrum.
    for scale in (1, 4):
        y = x if scale == 1 else resample_poly(x, scale, 1)
        track = pitch_track(y, sr*scale, .8*hz, 1.22*hz, hop=hop*scale)
        cents = 1200*np.log2(track.f0/hz)
        good = np.isfinite(cents) & (abs(cents) < 100) & (track.level_db > track.level_db.max()-28)
        if min_rate is not None or (good.mean() >= .75 and abs(np.median(cents[good])) <= 55):
            break
        if sr/hz >= 24 or scale == 4:
            raise ValueError('expected a sustained note at the supplied pitch')
    if not good.any():
        raise ValueError('expected a sustained note at the supplied pitch')
    z = median_filter(np.interp(track.t, track.t[good], cents[good]), size=3, mode='nearest')
    t = np.arange(len(x))/sr
    phase = np.cumsum(np.exp2(np.interp(t, track.t, z)/1200.))*(2*np.pi*hz/sr)
    half = round(.025*sr)
    window = np.hanning(2*half+1)
    window /= window.sum()
    offsets = np.arange(half+1, len(x)-half-1, hop)
    keep = (offsets > sr*.25) & (offsets < len(x)-sr*.25)
    if min_rate is not None:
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
        if min_rate is None:
            rows.append(float(np.median(db[keep])))
            continue
        band = sosfiltfilt(filt, db)[keep]
        cross = float(band @ pitch)
        corr = cross/max(1.e-12, np.linalg.norm(band)*np.sqrt(energy))
        rows.append((float(np.median(db[keep])), float(10.*cross/energy),
                     float(np.std(band)), float(np.clip(corr, -1., 1.))))
    if min_rate is None:
        peak = max(rows)
        return tuple(v-peak for v in rows)
    peak = max(row[0] for row in rows)
    return tuple(PartialMotion(level-peak, slope, spread, corr) for level, slope, spread, corr in rows)


def fit_vibrato_colour(audio, sr, hz, *, count=12, min_rate=3., baseline=None):
    """Estimate bounded slopes for vibrato_colour at the same written pitch.

    Pass a dry mono baseline rendered with vibrato_colour=0 at the same
    rate and pitch to subtract the response already present in the model.
    The durations and phases need not match. Without a baseline, shrink
    the estimate to leave room for the string and body response.
    """
    measured = partial_motion(audio, sr, hz, count=count, min_rate=min_rate)
    if not measured:
        raise ValueError("no reliable vibrato cycles")
    if baseline is not None:
        original = partial_motion(baseline, sr, hz, count=count, min_rate=min_rate)
        if not original:
            raise ValueError("no reliable vibrato cycles in baseline")
        return tuple(float(np.clip(m.slope_db - b.slope_db, -4., 4.))
                     if m.relative_db >= -35. and abs(m.correlation) >= .25 else 0.
                     for m, b in zip(measured, original, strict=True))
    return tuple(float(np.clip(.65*m.slope_db, -4., 4.))
                 if m.relative_db >= -35. and abs(m.correlation) >= .25 else 0. for m in measured)


def _bowed_spectrum(reference, baseline, points):
    """Regularize a local transfer estimate and preserve modeled harmonic power."""
    if not reference or not baseline:
        raise ValueError("no reliable vibrato cycles in baseline")
    target, dry = (np.array(rows) for rows in (reference, baseline))
    # Avoid fitting the microphone noise floor or boosting a missing mode.
    weight = np.interp(np.minimum(target, dry), (-48., -32.), (0., .85))
    delta = np.clip(weight * (target - dry), -12., 12.)
    power = 10.**(dry/10.)
    # Center the correction in dB, respecting the gain bounds on both sides.
    lo, hi = -12., 12.
    for _ in range(32):
        mid = (lo + hi)/2
        gains = 10.**(np.clip(delta - mid, -12., 12.)/20.)
        if power @ (gains**2) > power.sum():
            lo = mid
        else:
            hi = mid
    result = []
    for t, *old in points or ((0.,),):
        old.extend([1.] * (len(gains)-len(old)))
        for i, gain in enumerate(gains):
            old[i] = min(16., float(gain)*old[i])
        result.append((t, *old))
    return tuple(result)


def fit_bowed_note(instrument, audio, sr, pitch, *, velocity=.65, count=12, min_rate=3., seed=784,
                   fit_spectrum=False):
    """Return Note.param arguments from one sustained violin or cello note.

    Supply the intended MIDI pitch and dry mono audio. The comparison voice
    uses the instrument's fingering, envelope and vibrato profile. Reuse
    the returned colour at this pitch, overriding depth or rate as needed.
    No waveform, phase or time series is returned.

    With fit_spectrum=True also match the relative partial levels of this
    pitch. The resulting partial_gain_points include any existing instrument
    gain curves. Independent bow fluctuations are disabled only for analysis.
    """
    if not isinstance(instrument, (Violin, Cello)):
        raise TypeError("expected Violin or Cello")
    if type(fit_spectrum) is not bool:
        raise ValueError("fit_spectrum must be a boolean")
    if type(pitch) is not int or not 0 <= pitch <= 127:
        raise ValueError("expected an integer MIDI pitch")
    if isinstance(velocity, bool) or not isinstance(velocity, (int, float)) or not 0. < velocity <= 1.:
        raise ValueError("expected velocity in (0,1]")
    hz = 440.*np.exp2((pitch-69)/12.)
    cycles = measure_vibrato_cycles(audio, sr, hz, min_rate=min_rate)
    if cycles is None:
        raise ValueError("no reliable vibrato cycles")
    params = dict(vibrato=cycles.depth_cents/100., vibrato_rate=cycles.rate_hz)
    controls = dict(params, vibrato_colour=0.)
    if fit_spectrum:
        controls["bow_fluctuation"] = 0.
    voice = Voice(hz, pitch, len(audio)/sr, velocity, controls)
    dry = instrument.voice(voice, RenderContext(sr, 60.), np.random.default_rng(seed))[:len(audio)]
    if fit_spectrum:
        ref, base = (partial_motion(y, sr, hz, count=count, min_rate=min_rate) for y in (audio, dry))
        params["partial_gain_points"] = _bowed_spectrum([p.relative_db for p in ref], [p.relative_db for p in base],
                                                       instrument.partial_gain_points)
        params["vibrato_colour"] = tuple(
            float(np.clip(.65*m.slope_db - b.slope_db, -4., 4.))
            if m.relative_db >= -35. and abs(m.correlation) >= .25 else 0.
            for m, b in zip(ref, base, strict=True))
    else:
        params["vibrato_colour"] = fit_vibrato_colour(audio, sr, hz, count=count, min_rate=min_rate, baseline=dry)
    return params


def fit_finger_pulses(audio, sr, pitch):
    """Measure upward vibrato on an isolated, onset-trimmed guitar tone.

    Return (start, crest, end, depth) tuples in seconds and semitones.
    Empty means no supported push. The recording must start at rest
    on the written pitch and contain no other notes or sustained bend.
    """
    x = np.asarray(audio, dtype=float)
    if (type(sr) is not int or not 12000 <= sr <= 192000 or x.ndim != 1
            or not .4*sr <= x.size <= 20*sr or not np.isfinite(x).all()
            or type(pitch) not in (int, float) or not 40 <= pitch <= 88):
        raise ValueError("expected 0.4..20 seconds of mono guitar and a MIDI pitch in 40..88")
    hz = 440.*2**((pitch-69)/12.)
    hop = round(.005*sr)
    track = pitch_track(x, sr, min(.72*hz, 100.), 1.22*hz, hop=hop, threshold=.26, floor_db=32)
    keys = 69.+12*np.log2(track.f0/440.)
    valid = np.isfinite(keys) & (abs(keys-pitch) < 1.55)
    opening = valid & (track.t >= .035) & (track.t < .16)
    if opening.sum() < 10 or valid.mean() < .7:
        return ()
    anchor = np.median(keys[opening])
    if abs(anchor-pitch) > .48:
        return ()
    y = gaussian_filter1d(median_filter(np.interp(track.t, track.t[valid], keys[valid]), 3), 1.6)-anchor
    peaks, _ = find_peaks(y, prominence=.09, distance=round(.105*sr/hop))
    result = []
    for i, peak in enumerate(peaks):
        if track.t[peak] < .16 or y[peak] < .09:
            continue
        low = max(0, peak-round(.65*sr/hop), peaks[i-1] if i else 0)
        high = min(len(y)-1, peak+round(.65*sr/hop), peaks[i+1] if i+1 < len(peaks) else len(y)-1)
        left = low+int(np.argmin(y[low:peak]))
        right = peak+int(np.argmin(y[peak:high+1]))
        # A long stationary lead-in is not part of the rise.
        threshold = .08*y[peak]
        near = np.flatnonzero(y[left:peak] <= threshold)
        if near.size:
            left += int(near[-1])
        near = np.flatnonzero(y[peak:right+1] <= threshold)
        if near.size:
            right = peak+int(near[0])
        if (min(peak-left, right-peak) < 4 or valid[left:right].mean() < .8
                or max(y[left], y[right]) > .55*y[peak]):
            continue
        result.append((float(track.t[left]), float(track.t[peak]), float(track.t[right]), float(y[peak])))
    return tuple(result)


def fit_finger_style(notes, sr):
    """Pool isolated (MIDI pitch, audio) notes of one vibrato style.

    Fit timing and depth without retaining a pitch contour. Each note
    contributes once regardless of duration. Single pushes contribute
    their attack and depth but do not determine the repetition period.
    """
    takes = []
    periods = []
    for pitch, audio in notes:
        rows = np.asarray(fit_finger_pulses(audio, sr, pitch))
        if not len(rows):
            continue
        start, top, end, depth = rows.T
        width = end-start
        if len(rows) > 1:
            periods.append(float(np.median(np.diff(top))))
        takes.append([start[0], np.median(width), np.median((top-start)/width),
                      np.median(depth[1:] if len(rows) > 1 else depth), depth[0]])
    if len(takes) < 3 or not periods:
        raise ValueError("need three voiced notes including at least one repeated push")
    period = float(np.median(periods))
    delay, width, crest, depth, first = np.median(takes, axis=0).tolist()
    return FingerStyle(delay, period, float(np.clip(width/period, .2, 1.)), crest, depth, first)


def fit_finger_hand(notes, sr):
    """Pool (wire, MIDI pitch, mono audio) drills of the same playing style.

    Three complete sequences per string are needed to distinguish the
    initial interval from subsequent ones. Use pooled timing elsewhere.
    """
    grouped = {}
    for wire, pitch, audio in notes:
        if type(wire) is not int or not 1 <= wire <= 6:
            raise ValueError("expected string 1..6")
        pulses = fit_finger_pulses(audio, sr, pitch)
        if len(pulses) >= 3:
            grouped.setdefault(wire, []).append(np.array(pulses))
    if not any(len(group) >= 3 for group in grouped.values()):
        raise ValueError("need three notes on one string with at least three pushes each")

    def pool(group):
        controls = []
        for rows in group:
            start, peak, end, depth = rows.T
            width = end-start
            controls.append((peak[0], peak[1]-peak[0], np.median(np.diff(peak)[1:]),
                             np.median(width), np.median((peak-start)/width), np.median(depth[1:]), depth[0]))
        first, opening, period, width, crest, depth, initial = np.median(controls, axis=0).tolist()
        duty = float(np.clip(width/period, .2, 1.))
        delay = max(0., first-duty*period*crest)
        return FingerStyle(delay, period, duty, crest, depth, initial), max(opening, duty*period)

    fallback, _ = pool([take for group in grouped.values() for take in group])
    return FingerHand(fallback, tuple((wire, *pool(group)) for wire, group in sorted(grouped.items())
                                      if len(group) >= 3))


def bow_spread(audio, sr, pitch, *, count=3):
    """Relative partial level standard deviations in dB on one held bow.

    Locate the note by its harmonic energy, ignoring subsonic noise.
    Measure 80 ms Hann frames every 20 ms, 250–800 ms after entry.
    Use a single sustained pitch, mono audio and up to 2 s lead-in.
    """
    x = np.asarray(audio, dtype=float)
    if (type(sr) is not int or not 12000 <= sr <= 192000 or x.ndim != 1
            or x.size < round(.8*sr) or not np.isfinite(x).all()):
        raise ValueError("expected finite mono sustain at 12–192 kHz")
    if type(pitch) not in (int, float) or not 36 <= pitch <= 105 or type(count) is not int or not 1 <= count <= 12:
        raise ValueError("expected MIDI pitch 36..105 and 1..12 partials")
    hz = 440.*2**((pitch-69)/12.)
    if (count+.2)*hz >= sr/2:
        raise ValueError("partials exceed Nyquist")
    width, hop = round(.08*sr), round(.02*sr)
    frames = np.lib.stride_tricks.sliding_window_view(x[:3*sr], width)[::hop]
    size = 1 << int(.32*sr).bit_length()
    grid = np.fft.rfftfreq(size, 1/sr)
    p = abs(np.fft.rfft(frames*np.hanning(width), size))**2
    bands = np.stack([p[:, abs(grid-j*hz) < .16*hz].sum(axis=1) for j in range(1, count+1)])
    energy = bands.sum(axis=0)
    total = p[:, grid >= .65*hz].sum(axis=1)
    present = ((energy > max(1.e-12, .02*energy.max())) & (energy > .08*total)
               & (energy > .0001*p.sum(axis=1)))
    hits = np.flatnonzero(present[:-2] & present[1:-1] & present[2:])
    if not len(hits):
        raise ValueError("no stable harmonic entry")
    first = hits[0]+round(.25*sr/hop)
    end = first+1+int((.55*sr-width)//hop)
    if end > len(total) or not present[first:end].all():
        raise ValueError("insufficient sustain after harmonic entry")
    db = 10.*np.log10(1.e-7+bands[:, first:end]/total[first:end])
    return db.std(axis=1)


def fit_bow_rolloff(keys, recorded, rendered, *, corner_hz=3000.):
    """Fit a cut-only body_curve for overly bright high bow harmonics.

    Inputs are paired note-by-harmonic dB levels, fundamental first. Use
    low modes as an energy reference, then estimate the loss per octave
    above the corner. Pool takes within each pitch before pooling pitches.
    No correction is returned without support from three distinct keys.
    """
    if type(corner_hz) not in (int, float) or not 1000 <= corner_hz <= 8000:
        raise ValueError("corner_hz must be between 1000 and 8000")
    keys, ref, dry = _bow_levels(keys, recorded, rendered)
    modes = 440.*np.exp2((keys[:, None].astype(float)-69.)/12.)*np.arange(1, ref.shape[1]+1)
    low = modes <= corner_hz
    scale = np.log(10.)/10.
    distance = np.clip(np.log2(modes/corner_hz), 0., 1.)
    slopes = []
    for pitch in np.unique(keys):
        takes = []
        for i in np.flatnonzero(keys == pitch):
            if not low[i].any():
                continue
            a, b = [row - np.logaddexp.reduce(row[low[i]]*scale)/scale for row in (ref[i], dry[i])]
            valid = (distance[i] >= .25) & (np.minimum(a, b) > -55.)
            if valid.sum() >= 2:
                takes.append(np.median((a[valid]-b[valid])/distance[i, valid]))
        if takes:
            slopes.append(np.median(takes))
    if len(slopes) < 3 or np.median(slopes) >= -1.:
        return ()
    loss = float(max(-12., np.median(slopes)))
    return ((float(corner_hz), 0.), (2.*corner_hz, loss), (20000., loss), (24000., 0.))


def _bow_levels(keys, recorded, rendered):
    keys = np.asarray(keys)
    ref, dry = (np.asarray(x, dtype=float) for x in (recorded, rendered))
    if (keys.ndim != 1 or keys.dtype.kind not in 'iu' or np.any((keys < 0) | (keys > 127))
            or ref.ndim != 2 or dry.shape != ref.shape or len(ref) != len(keys)
            or not 4 <= ref.shape[1] <= 27 or not np.isfinite(ref).all() or not np.isfinite(dry).all()
            or len(np.unique(keys)) < 3):
        raise ValueError("expected paired levels of 4..27 harmonics across at least three MIDI pitches")
    return keys, ref, dry


def fit_bow_body(keys, recorded, rendered):
    """Estimate a body_curve from paired harmonic levels in dB, fundamental first.

    Render the calibration notes without a body_curve. A separate unknown
    loudness per note absorbs the difference in recording gain. The residual
    response is shared across partial orders and pitches at 1/4 octave spacing.
    """
    keys, ref, dry = _bow_levels(keys, recorded, rendered)
    semitones = keys.astype(float)[:, None] - 69. + 12.*np.log2(np.arange(1, ref.shape[1]+1))
    grid = np.arange(-72., 94., 3.)
    basis = np.maximum(0., 1.-np.abs(semitones[..., None]-grid)/3.)
    scale = np.log(10.)/10.

    def relative(levels):
        return levels - np.logaddexp.reduce(levels*scale, axis=1, keepdims=True)/scale

    ref, dry = relative(ref), relative(dry)
    confidence = np.interp(np.minimum(ref, dry), (-48., -32.), (0., 1.))
    delta = ref - dry
    gains = np.zeros(len(grid))
    for _ in range(8):
        # Robust least squares. Centering per note eliminates its gain term.
        residual = delta - basis @ gains
        residual -= np.median(residual, axis=1, keepdims=True)
        weights = confidence / np.maximum(1., np.abs(residual)/4.)
        norm = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1.e-10)
        centered = basis - (norm[..., None]*basis).sum(axis=1, keepdims=True)
        design = centered.reshape(-1, len(grid))
        target = delta - (norm*delta).sum(axis=1, keepdims=True)
        weighted = design.T * weights.ravel()
        gains = np.linalg.solve(weighted @ design + 3.*np.eye(len(grid)), weighted @ target.ravel())
    gains[[0, -1]] = 0.
    return tuple((float(hz), float(db)) for hz, db in zip(440.*np.exp2(grid/12.), gains.clip(-10., 10.), strict=True))


@dataclass(frozen=True)
class BowBodySelection:
    """Selected body_curve and mean held-pitch errors at 0, 25, 50, 75 and 100%."""

    body_curve: tuple[tuple[float, float], ...]
    strength: float
    errors_db: tuple[float, ...]
    pitches: int


def select_bow_body(keys, recorded, rendered):
    """Choose curve strength for a single timbre, holding out each pitch in turn.

    Use paired harmonic levels as for fit_bow_body. All repeats of one
    pitch stay in the same fold. The proxy applies gains at nominal
    harmonic frequencies, then normalizes each note to unit power.
    Keep the uncorrected voice unless a majority of pitches improve and
    the mean improvement exceeds one paired standard error. This rule
    is a heuristic, not a significance test. Check the returned curve
    on separate recordings by rendering with body_curve=selection.body_curve.
    """
    curve = fit_bow_body(keys, recorded, rendered)
    keys = np.asarray(keys)
    pitches = np.unique(keys)
    if len(pitches) < 4:
        raise ValueError("curve selection requires at least four distinct pitches")
    ref, dry = (np.asarray(x, dtype=float) for x in (recorded, rendered))
    scale = np.log(10.)/10.

    def relative(x):
        return x - np.logaddexp.reduce(x*scale, axis=-1, keepdims=True)/scale

    strengths = np.linspace(0., 1., 5)
    errors = []
    for pitch in pitches:
        train = keys != pitch
        hz, db = np.asarray(fit_bow_body(keys[train], ref[train], dry[train])).T
        partials = 440.*np.exp2((float(pitch)-69.)/12.)*np.arange(1, ref.shape[1]+1)
        change = np.interp(np.log2(partials), np.log2(hz), db)
        preview = dry[None, ~train] + strengths[:, None, None]*change
        errors.append(np.abs(relative(preview) - relative(ref[~train])).mean(axis=(1, 2)))
    scores = np.asarray(errors)
    mean = scores.mean(axis=0)
    benefit = scores[:, :1] - scores
    threshold = benefit.std(axis=0, ddof=1)/np.sqrt(len(pitches))
    keep = (benefit.mean(axis=0) > threshold) & ((benefit > 0.).mean(axis=0) > .5)
    keep[0] = True
    strength = float(strengths[np.argmin(np.where(keep, mean, np.inf))])
    selected = tuple((hz, strength*db) for hz, db in curve) if strength else ()
    return BowBodySelection(selected, strength, tuple(map(float, mean)), len(pitches))


def fit_bow_balance(keys, recorded, rendered):
    """Pool paired harmonic levels (dB, fundamental first) into a bow_balance.

    Use one timbre per fit and render with bow_balance disabled. Each row
    can have its own overall gain. Equal weight per MIDI key avoids bias
    from repeated takes. Ignore weak partials and shrink small corrections.
    """
    keys = np.asarray(keys)
    ref, dry = (np.asarray(x, dtype=float) for x in (recorded, rendered))
    if (keys.ndim != 1 or keys.dtype.kind not in 'iu' or np.any((keys < 0) | (keys > 127))
            or ref.ndim != 2 or dry.shape != ref.shape or len(ref) != len(keys)
            or not 4 <= ref.shape[1] <= 27 or not np.isfinite(ref).all() or not np.isfinite(dry).all()):
        raise ValueError("expected paired rows of 4..27 harmonic levels and integer MIDI keys")
    pitches = np.unique(keys)
    if len(pitches) < 3:
        raise ValueError("expected at least three distinct pitches")

    def relative(levels):
        scale = np.log(10.)/10.
        return levels - np.logaddexp.reduce(levels*scale, axis=1, keepdims=True)/scale

    ref, dry = relative(ref), relative(dry)
    weight = np.interp(np.minimum(ref, dry), (-48., -32.), (0., 1.))
    delta = (ref-dry)*weight
    typical = np.median([np.median(delta[keys == key], axis=0) for key in pitches], axis=0)
    gains = np.sign(typical)*np.maximum(0., np.abs(typical)-.75)
    return tuple(map(float, np.clip(gains, -12., 12.)))


def fit_bow_variation(keys, recorded, rendered):
    """Estimate a bow_variation table for one instrument from paired level spreads.

    Pass one pitch per row and N by H standard deviations in dB of
    each partial's share of total power, using the same frame lengths.
    First pool repeated takes by pitch, then nearby keys. One row of
    factors is returned per measured key, with no phase data.
    """
    k, a, b = (np.asarray(x, dtype=float) for x in (keys, recorded, rendered))
    if (k.ndim != 1 or len(np.unique(k)) < 3 or not np.all((k >= 0) & (k <= 127))
            or a.ndim != 2 or a.shape != b.shape or len(a) != len(k) or not 1 <= a.shape[1] <= 24
            or not np.isfinite([a, b]).all() or np.any(a < 0.) or np.any(b < 0.)):
        raise ValueError("expected three distinct pitches and paired finite nonnegative level spreads")
    # Near-stationary partials should not yield arbitrarily large ratios.
    ratios = np.log((a+.1)/(b+.1))
    axis = np.unique(k)
    centers = np.stack([np.median(ratios[k == key], axis=0) for key in axis])
    rows = []
    for key in axis:
        local = np.median(centers[abs(axis-key) <= 4.], axis=0)
        values = np.clip(np.exp(.85*local), .35, 2.4)
        rows.append((float(key), *values.tolist()))
    return tuple(rows)


def fit_bow_response(instrument, notes, sr, *, count=12, min_rate=3., seed=784, steady=False,
                     pool_repeats=False):
    """Fit a replacement bow_response table for slurs and individual notes.

    Each item is (MIDI key, normalized velocity, mono sustain). Existing
    response rows are replaced. Static and time-varying partial gains are
    excluded from the calibration voice. The output contains only relative
    levels, one dB correction per harmonic. Missing high partials use 0 dB.
    For sustained tones without reliable vibrato use steady=True. This
    renders a non-vibrating calibration voice and fits levels alone.
    pool_repeats takes the median correction per harmonic across repeated
    takes of the same key and touch. Keep different strings in separate tables.
    """
    if not isinstance(instrument, (Violin, Cello)):
        raise TypeError("expected Violin or Cello")
    if type(steady) is not bool:
        raise ValueError("steady must be a boolean")
    if type(pool_repeats) is not bool:
        raise ValueError("pool_repeats must be a boolean")
    source = replace(instrument, bow_response=(), partial_gain_points=())
    if isinstance(source, Violin) and source.string_responses:
        source = replace(source, string_responses=())
    if isinstance(source, Cello) and source.string_responses:
        source = replace(source, string_responses=(), cello_string="neutral")
    rows = []
    for pitch, velocity, audio in notes:
        if steady:
            if type(pitch) is not int or not 0 <= pitch <= 127:
                raise ValueError("expected an integer MIDI pitch")
            if isinstance(velocity, bool) or not isinstance(velocity, (int, float)) or not 0. < velocity <= 1.:
                raise ValueError("expected velocity in (0,1]")
            hz = 440.*np.exp2((pitch-69)/12.)
            ref = steady_levels(audio, sr, hz, count=count)
            voice = Voice(hz, pitch, len(audio)/sr, velocity, dict(vibrato=0., bow_fluctuation=0.))
            dry = source.voice(voice, RenderContext(sr, 60.), np.random.default_rng(seed))[:len(audio)]
            base = steady_levels(dry, sr, hz, count=count)
            gains = _bowed_spectrum(ref, base, ())[0][1:]
        else:
            params = fit_bowed_note(source, audio, sr, pitch, velocity=velocity, count=count,
                                    min_rate=min_rate, seed=seed, fit_spectrum=True)
            gains = params["partial_gain_points"][0][1:]
        db = [float(20.*np.log10(g)) for g in gains]
        rows.append((pitch, velocity, *db, *([0.] * (count-len(db)))))
    if not rows:
        raise ValueError("expected at least one held note")
    if pool_repeats:
        groups = {}
        for key, touch, *correction in rows:
            groups.setdefault((key, touch), []).append(correction)
        rows = [(*key, *np.median(group, axis=0)) for key, group in groups.items()]
    return bow_response(rows)


def fit_violin_strings(instrument, notes, sr, *, count=12, steady=True, seed=784):
    """Fit (string, MIDI key, velocity, mono sustain) rows separately per string.

    Repeats at the same touch and pitch are pooled by median. The output
    replaces string_responses, retaining the global fallback for other strings.
    """
    if not isinstance(instrument, Violin) or instrument.violin_model != 'concert':
        raise TypeError("expected a concert violin")
    groups = {}
    for name, key, velocity, audio in notes:
        if name not in ('G', 'D', 'A', 'E'):
            raise ValueError("expected an explicit violin string")
        groups.setdefault(name, []).append((key, velocity, audio))
    if not groups:
        raise ValueError("expected at least one held note")
    return tuple(
        (name, fit_bow_response(replace(instrument, violin_string=name), group, sr, count=count,
                                steady=steady, seed=seed, pool_repeats=True))
        for name, group in sorted(groups.items())
    )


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
