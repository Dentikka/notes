"""Measure harmonic motion and fit phase coloration on bowed notes."""

import numpy as np

from notes.engine.bow_texture import rotate

_CENTERS = (350, 490, 650, 850, 1050, 1250, 1450, 1700, 2000, 2350, 2600, 3200, 4200, 4900)
_DECAYS = (.00022, .00055, .0011, .002)


def bow_phase_motion(audio, sr, hz):
    """Measure H2–H5 phase changes relative to the fundamental of a held note.

    Pass an isolated, steady mono excerpt of 0.3 to 2 seconds and its
    approximate frequency in Hz. Rows are partials, columns are median
    absolute phase changes in radians over about 5, 20, 50 and 100 ms.
    A row is NaN if either component is below -28 dB relative to the
    strongest of H1–H5. No absolute phase or audio leaves the measurement.
    """
    x = np.asarray(audio)
    if (type(sr) is not int or not 16000 <= sr <= 96000 or x.ndim != 1
            or x.dtype.kind != 'f' or not .3*sr <= len(x) <= 2*sr or not np.isfinite(x).all()
            or type(hz) not in (int, float, np.float64) or not 300 <= hz <= min(.09*sr, 2000.)):
        raise ValueError("expected a mono sustain, 16–96 kHz and a resolved fundamental and first five modes")
    peak = np.max(abs(x))
    if peak < 1.e-10:
        raise ValueError("silent note")
    x = x.astype(float)/peak
    size = 1 << (3*len(x)).bit_length()
    power = abs(np.fft.rfft(x*np.hanning(len(x)), size))**2
    grid = np.fft.rfftfreq(size, 1./sr)
    region = abs(grid-hz) < .04*hz
    if power[region].sum() < 1.e-5*power.sum() or not power[region].sum():
        raise ValueError("no energy at expected fundamental")
    center = (power[region] @ grid[region])/power[region].sum()
    width, hop = round(.02*sr), round(.005*sr)
    frames = np.lib.stride_tricks.sliding_window_view(x, width)[::hop]
    h = np.arange(1, 6)
    phase = 2*np.pi*center/sr*np.arange(width)[:, None]*h
    z = frames @ (np.hanning(width)[:, None]*np.exp(-1j*phase))
    db = 20.*np.log10(np.maximum(abs(z), 1.e-12))
    valid = np.median(db - db.max(axis=1, keepdims=True), axis=0) > -28.
    unit = z/np.maximum(abs(z), 1.e-12)
    residual = unit[:, 1:]*np.conj(unit[:, :1])**h[1:]
    result = np.empty((4, 4))
    for i, lag in enumerate((1, 4, 10, 20)):
        delta = np.angle(residual[lag:]*np.conj(residual[:-lag]))
        result[:, i] = np.median(abs(delta), axis=0)
    result[~(valid[0] & valid[1:])] = np.nan
    return result


def _shape(wave, sr):
    width = round(.04*sr)
    frames = wave[:12*width].reshape(12, width)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    if rms.max() < 1.e-9 or np.any(rms < rms.max()*1.e-4):
        raise ValueError("need a continuous stroke aligned at onset")
    normalized = frames/rms[:, None]
    peaks = 20.*np.log10(np.max(abs(normalized), axis=1))
    skew = abs(np.mean(normalized[2:]**3, axis=1))
    full = 10.*np.log10(np.max(wave**2)/np.mean(wave**2))
    return np.array([np.median(peaks[:2]), np.median(peaks[2:]), np.median(skew), full])


def fit_bow_phase(notes, sr):
    """Estimate body_phase for a violin or cello using mono attacks.

    Pass (MIDI key, recording, preview) triples aligned at bow onset with
    at least 500 ms of audio. Render previews with body_phase=(). Repeats
    share one vote per pitch. Return () without a consistent improvement.
    Only peak ratios and absolute skewness are compared, never sample phase.
    """
    if type(sr) is not int or not 16000 <= sr <= 96000:
        raise ValueError("expected 16–96 kHz")
    choices = [()] + [(f, tau) for f in _CENTERS for tau in _DECAYS]
    groups = {}
    for key, reference, preview in notes:
        if type(key) is not int or not 0 <= key <= 127:
            raise ValueError("expected integer MIDI key")
        x, y = (np.asarray(z, dtype=float) for z in (reference, preview))
        n = round(.5*sr)
        if any(z.ndim != 1 or len(z) < n or not np.isfinite(z[:n]).all() for z in (x, y)):
            raise ValueError("expected two finite mono attacks of at least half a second")
        target = _shape(x[:n], sr)
        # One unit of asymmetry is a large change relative to a 1 dB peak shift.
        weights = np.array([1., 1., 3., 1.])
        def loss(wave, weights=weights, target=target):
            return np.mean(weights*abs(_shape(wave, sr)-target))

        values = [loss(y[:n])]
        values.extend(loss(rotate(y[:n], sr, section)) for section in choices[1:])
        groups.setdefault(key, []).append(values)
    if len(groups) < 4:
        raise ValueError("need at least four distinct keys")
    errors = np.stack([np.mean(group, axis=0) for group in groups.values()])
    # Reject improvements attributable to a single favourable key.
    delta = errors-errors[:, :1]
    worst = (delta.sum(0)-delta.min(0))/(len(groups)-1)
    best = int(worst.argmin())
    return choices[best] if worst[best] < -.025 else ()
