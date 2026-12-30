"""Fit one smooth all-pass section from peak statistics across bowed notes."""

import numpy as np

from notes.engine.bow_texture import rotate

_CENTERS = (350, 490, 650, 850, 1050, 1250, 1450, 1700, 2000, 2350, 2600, 3200, 4200, 4900)
_DECAYS = (.00022, .00055, .0011, .002)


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
