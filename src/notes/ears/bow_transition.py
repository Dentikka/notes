"""Short-window diagnostics for a labelled two-note interval."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter


@dataclass(frozen=True)
class BowTransition:
    time: np.ndarray
    pitch: np.ndarray
    level_db: np.ndarray
    periodicity: np.ndarray
    center: float
    width: float
    dip_db: float
    minimum_periodicity: float
    first_pitch: float
    second_pitch: float

    def finger_controls(self, *, transfer=False):
        """Estimate Note.finger_change kwargs from an isolated interval.

        Invert the 15–85% width of the smoothstep pitch path. The level dip
        is an estimate because the two notes can radiate differently.
        Use a minimum width for abrupt changes below analysis resolution.
        For transfer to a different take, keep short shifts fast and
        shrink long glides halfway towards a 400 ms reference gesture.
        """
        if type(transfer) is not bool:
            raise ValueError("transfer must be a boolean")
        fraction = 2.*np.sin(np.arcsin(.7)/3.)
        width = float(np.clip(self.width/fraction, .01, 1.))
        if transfer:
            # Interpolate between regimes for ambiguous intermediate widths.
            weight = np.clip((self.width-.045)/.055, 0., 1.)
            width = float(.01 + weight*(.5*(width+.4)-.01))
        return dict(transition=width, dip_db=float(np.clip(self.dip_db, 0., 24.)),
                    dip_time=float(np.clip(width, .14, .5)))


def bow_transition(audio, sr, first, second, *, start, end, tuning=440., window=.024):
    """Measure an isolated 3–8 semitone change with sustained flanks.

    start and end bracket the change in seconds. Use normalized autocorrelation
    in a restricted pitch interval every millisecond. Width is the elapsed
    time between 15% and 85% of the observed pitch change. Abrupt transitions
    are resolution limited. Periodicity is a quality diagnostic, not pitch
    confidence or a measure of bow force.
    """
    x = np.asarray(audio, dtype=float)
    if (x.ndim != 1 or not np.isfinite(x).all() or not isinstance(sr, int) or sr < 8000
            or not np.isfinite([first, second, start, end, tuning, window]).all()
            or not 3 <= abs(first-second) <= 8 or not .01 <= window <= .08 or tuning <= 0
            or not .2 <= start < end <= len(x)/sr-.2):
        raise ValueError('expected a finite two-note interval with 200 ms flanks')
    lo, hi = sorted((first, second))
    bounds = tuning*2**((np.array([lo-1, hi+1])-69)/12)
    size = int(round(window*sr))
    if bounds[0]*window < 3 or bounds[1] > .2*sr:
        raise ValueError('pitch interval outside analysis range')
    centers = np.arange(round((start-.15)*sr), round((end+.15)*sr), round(.001*sr))
    lags = np.arange(int(sr/bounds[1]), int(np.ceil(sr/bounds[0]))+1)
    time = centers/sr
    pitch, level, periodicity = np.empty((3, len(time)))
    nfft = 1 << (size+int(lags[-1])).bit_length()
    for i, center in enumerate(centers):
        y = x[center-size//2:center-size//2+size]
        y = y-y.mean()
        power = np.r_[0., np.cumsum(y*y)]
        level[i] = 10*np.log10(1e-20+power[-1]/size)
        ac = np.fft.irfft(abs(np.fft.rfft(y, nfft))**2, nfft)[lags]
        corr = ac/np.sqrt(np.maximum(power[size-lags]*(power[-1]-power[lags]), 1e-30))
        j = int(np.argmax(corr))
        periodicity[i] = np.clip(corr[j], -1., 1.)
        lag = float(lags[j])
        if 0 < j < len(lags)-1:
            a, b, c = corr[j-1:j+2]
            if a-2*b+c < 0:
                lag += .5*(a-c)/(a-2*b+c)
        pitch[i] = 69+12*np.log2(sr/(lag*tuning))

    pitch = median_filter(pitch, size=5, mode='nearest')
    before, after = time < start-.025, time > end+.025
    p, q = (float(np.median(pitch[m])) for m in (before, after))
    if (abs(first-p) > .85 or abs(second-q) > .85
            or any(np.median(periodicity[m]) < .65 or np.median(level[m]) < -100 for m in (before, after))):
        raise ValueError('unsupported pitch or periodicity on sustained flanks')
    progress = (pitch-p)/(q-p)
    # One best split between the two states, robust to isolated excursions.
    loss = np.clip(progress, 0., 1.)
    mid = int(np.argmin(np.cumsum(2*loss-1)))+1
    left = np.flatnonzero(progress[:mid] <= .15)
    right = np.flatnonzero(progress[mid:] >= .85)
    if not len(left) or not len(right) or not start-.03 <= time[mid] <= end+.03:
        raise ValueError('no supported transition near the annotation')
    width = time[mid+right[0]]-time[left[-1]]
    focus = abs(time-time[mid]) <= .045
    anchor = .5*(np.median(level[before])+np.median(level[after]))
    return BowTransition(time, pitch, level, periodicity, float(time[mid]), float(width),
                         float(anchor-level[focus].min()), float(periodicity[focus].min()), p, q)
