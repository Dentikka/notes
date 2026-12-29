"""Estimate slow independent level and harmonic tilt motion on one held bow."""
import numpy as np


def fit_bow_treble(reference, preview, sr, duration, *, knots=6, repeats=()):
    """Fit residual high-band motion after applying the broad bow contour.

    Supply the same reference and previews rendered with fit_bow_contour's
    controls, without bow_edge or bow_air. Use mono audio at 24 kHz or above.
    """
    if type(sr) is not int or sr < 24000:
        raise ValueError("bow treble needs at least 24 kHz")
    positions, curves = _motion(reference, preview, sr, duration, knots, repeats,
                                ((3500, 7000), (7000, 10500)))
    return {key: tuple(zip(positions, np.clip(curve, -6., 6.).tolist(), strict=True))
            for key, curve in zip(("bow_edge", "bow_air"), curves[1:], strict=True)}


def fit_bow_contour(reference, preview, sr, duration, *, knots=6, repeats=()):
    """Return keyword arguments for Note.param or a bowed instrument.

    Use mono takes of the same sustained pitch, without existing dynamics
    or colour controls. Optional repeats are previews with fresh seeds.
    Duration is the intended gate in seconds. Leave at
    least that much audio after the first clear attack in both recordings.
    Fits relative changes only, preserving the existing mean timbre.
    """
    positions, curves = _motion(reference, preview, sr, duration, knots, repeats, ((1800, 6000),))

    def points(values, limit):
        return tuple(zip(positions, np.clip(values, -limit, limit).tolist(), strict=True))

    return dict(bow_dynamics=points(curves[0], 6.), bow_colour=points(curves[1]/3., 2.5),
                bow_tilt=0., bow_noise_response=0.)


def _motion(reference, preview, sr, duration, knots, repeats, bands):
    if type(sr) is not int or not 16000 <= sr <= 192000:
        raise ValueError("invalid sample rate")
    if type(knots) is not int or not 3 <= knots <= 12:
        raise ValueError("expected 3..12 knots")
    if type(duration) not in (int, float) or not .8 <= duration <= 20.:
        raise ValueError("expected 0.8..20 seconds of sustained bow")
    hop = round(.02*sr)
    width = round(.12*sr)
    n = round(duration*sr)
    positions = np.linspace(.15, duration-.15, knots)
    freq = np.fft.rfftfreq(width, 1/sr)
    window = np.hanning(width)

    def trace(audio):
        x = np.asarray(audio, dtype=float)
        if x.ndim != 1 or len(x) < n or not np.isfinite(x).all():
            raise ValueError("expected a finite mono stroke")
        power = np.mean(x[:len(x)//hop*hop].reshape(-1, hop)**2, axis=1)
        if power.max() < 1.e-14:
            raise ValueError("silent stroke")
        start = hop*int(np.argmax(power >= .04*power.max()))
        if start+n > len(x):
            raise ValueError("insufficient audio after onset")
        frames = np.lib.stride_tricks.sliding_window_view(x[start:start+n], width)[::hop]
        levels = abs(np.fft.rfft(frames*window))**2
        total = levels.sum(axis=1)
        if np.min(total) < .001*np.max(total):
            raise ValueError("expected continuous bow")
        traces = [10*np.log10(total)]
        for lo, hi in bands:
            upper = levels[:, (freq >= lo) & (freq < hi)].sum(axis=1)
            traces.append(10*np.log10(np.maximum(upper/total, 1.e-8 if lo >= 3500 else 1.e-6)))
        return np.stack(traces)

    previews = [trace(preview)]
    previews.extend(trace(x) for x in repeats)
    delta = trace(reference)-np.mean(previews, axis=0)
    clock = (np.arange(delta.shape[1])*hop+width/2)/sr
    sigma = max(.085, .52*(positions[1]-positions[0]))
    weight = np.exp(-.5*((clock[None, :]-positions[:, None])/sigma)**2)
    curves = delta @ (weight/weight.sum(axis=1, keepdims=True)).T
    curves -= curves.mean(axis=1, keepdims=True)

    return (positions/duration).tolist(), curves
