"""Audit an isolated acoustic attack against a supplied note-on timestamp."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt


def pluck_onset(audio, sr, expected_hz):
    """Sample offset of a sustained, isolated pluck, or None without support.

    Check early energy candidates against periodicity at the written pitch.
    Keep the earliest supported rise, including pick noise close to the
    string attack. Assumes a single note, not a phrase or a muted stroke.
    """
    x = np.asarray(audio)
    if (x.ndim != 1 or np.iscomplexobj(x) or not np.isfinite(x).all()
            or type(sr) is not int or sr < 16000 or not 35 <= expected_hz <= 1500):
        raise ValueError("expected finite mono audio, rate >= 16000 and pitch 35..1500 Hz")
    if len(x) < round(.4*sr):
        return None
    y = sosfiltfilt(butter(2, 25., fs=sr, btype="highpass", output="sos"), x.astype(float))
    frame = round(sr/450)
    power = np.mean(y[:len(y)//frame*frame].reshape(-1, frame)**2, axis=1)
    maximum = power.max()
    if maximum < 1.e-16:
        return None
    period = sr/expected_hz
    lags = np.arange(max(1, round(.97*period)), round(1.03*period)+1)
    length = round(.14*sr)
    size = 1 << (length+int(lags[-1])).bit_length()
    previous = -1
    for level in (.1, .2, .35, .55, .8):
        start = max(0, int(np.argmax(power >= maximum*level**2))-1)*frame
        if start == previous or start+round(.4*sr) > len(y):
            continue
        previous = start
        supported = 0
        for delay in (.02, .09, .16, .23):
            i = start+round(delay*sr)
            part = y[i:i+length]
            energy = np.r_[0., np.cumsum(part*part)]
            if energy[-1] < maximum*length*1.e-4:
                continue
            ac = np.fft.irfft(abs(np.fft.rfft(part, size))**2, size)[lags]
            norm = np.sqrt(np.maximum(energy[length-lags]*(energy[-1]-energy[lags]), 1.e-30))
            supported += int(np.max(ac/norm) >= .65)
        if supported >= 3:
            return start
    return None


@dataclass(frozen=True)
class OnsetCheck:
    """All times in seconds. A positive offset indicates a later energy rise."""
    offset: float | None
    peak_time: float
    peak_db: float
    anchor_db: float
    background_db: float
    usable: bool


def check_note_onset(audio: np.ndarray, sr: int, expected_hz: float, onset: float,
                     *, tolerance: float = .035) -> OnsetCheck:
    """Check a short isolated strike with at least 180 ms of pre-roll.

    The signal must contain only one strike. Estimate the first 5 ms
    energy rise in a pitch-relative band and validate the 15–55 ms
    level anchor against both peak and pre-strike noise. This flags
    suspect annotations without moving the audio or changing the score.
    Filter ringing or a loud action transient can affect the estimate.
    """
    raw = np.asarray(audio)
    if (raw.ndim != 1 or np.iscomplexobj(raw) or not np.isfinite(raw).all()
            or isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or sr < 8000):
        raise ValueError('expected finite mono audio and an integer sample rate of at least 8 kHz')
    if not np.isfinite([expected_hz, onset, tolerance]).all() or not 20 <= expected_hz < min(.45*sr, 7000.):
        raise ValueError('invalid note frequency or clock')
    if onset < .18 or onset+.1 > len(raw)/sr or tolerance < 0:
        raise ValueError('insufficient pre-roll or post-roll, or negative tolerance')
    filt = butter(3, [max(20., expected_hz*.78), min(.47*sr, 7000., expected_hz*4.5)],
                  fs=sr, btype='bandpass', output='sos')
    x = sosfiltfilt(filt, raw.astype(float))
    frame = int(.005*sr)
    frames = x[:len(x)//frame*frame].reshape(-1, frame)
    db = 10.*np.log10(1.e-16+np.mean(frames**2, axis=1))
    t = np.arange(len(db))*frame/sr-onset
    pre = float(np.median(db[(t >= -.18) & (t < -.075)]))
    peak = float(np.max(db))
    start = round(onset*sr)
    early = x[start+round(.015*sr):start+round(.055*sr)]
    anchor = float(10.*np.log10(1.e-16+np.mean(early**2)))
    indices = np.flatnonzero((t >= -.125) & (db > max(pre+10., peak-26.)))
    offset = float(t[indices[0]]) if indices.size else None
    usable = offset is not None and abs(offset) <= tolerance and anchor >= max(peak-20., pre+12.)
    return OnsetCheck(offset, float(t[np.argmax(db)]), peak, anchor, pre, usable)
