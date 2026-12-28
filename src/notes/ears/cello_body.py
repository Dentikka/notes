"""Choose a cello fingering response from isolated steady notes.

Only the two errors and the number of examples leave the comparison.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import resample_poly

from notes.engine.base import RenderContext, Voice
from notes.engine.instruments.orchestral import Cello

_RATE = 24000
_WINDOW = 12240


@dataclass(frozen=True)
class CelloReference:
    """One sustained mono note, with the attack and release already removed.

    Supply at least 510 ms of floating-point audio. Pitch is a MIDI note,
    string is C, G, D, A or auto, velocity is in (0,1].
    """

    audio: np.ndarray
    rate: int
    pitch: int
    string: str
    velocity: float


@dataclass(frozen=True)
class CelloBodyMatch:
    count: int
    absolute_db: float
    relative_db: float

    @property
    def relative_strings(self) -> bool:
        return self.relative_db < self.absolute_db


def _spectrum(wave, fundamental):
    if wave.ndim != 1 or len(wave) < _WINDOW or not np.isfinite(wave).all():
        raise ValueError("expected at least 510 ms of finite mono audio")
    start = (len(wave) - _WINDOW) // 2
    x = wave[start : start + _WINDOW]
    x = x - x.mean()
    peak = np.max(np.abs(x))
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("silent or invalid cello reference")
    power = abs(np.fft.rfft(x / peak * np.hanning(_WINDOW), 32768)) ** 2
    freq = np.fft.rfftfreq(32768, 1 / _RATE)
    bands = []
    for h in range(1, 17):
        center = h * fundamental
        width = min(0.42 * fundamental, 14 + 0.035 * center)
        bands.append(power[abs(freq - center) < width].sum())
    return 10 * np.log10(1.0e-9 + np.array(bands) / sum(bands))


def compare_cello_bodies(source: Cello, references: Iterable[CelloReference]) -> CelloBodyMatch:
    """Mean absolute error of the first 16 normalized harmonic levels, in dB.

    Both candidates use the supplied instrument settings and the same random
    seed. Auto assumes the highest playable string. Use known fingerings if
    available. Evaluate on separate notes before generalizing to another player.
    """
    if not isinstance(source, Cello):
        raise TypeError("expected a Cello")
    ctx = RenderContext(_RATE, 90.0)
    models = [replace(source, relative_strings=flag) for flag in (False, True)]
    errors = []
    for note in references:
        if not isinstance(note.rate, (int, np.integer)) or not 24000 <= note.rate <= 192000:
            raise ValueError("expected a sample rate from 24000 to 192000 Hz")
        if not isinstance(note.pitch, (int, np.integer)) or not 36 <= note.pitch <= 76:
            raise ValueError("expected MIDI pitch 36 through 76")
        if not isinstance(note.string, str) or note.string not in ("C", "G", "D", "A", "auto"):
            raise ValueError("expected cello string C, G, D, A or auto")
        if isinstance(note.velocity, bool) or not isinstance(note.velocity, (float, int)) or not 0 < note.velocity <= 1:
            raise ValueError("expected velocity in (0,1]")
        x = np.asarray(note.audio)
        if x.ndim != 1 or x.dtype.kind != "f" or len(x) * _RATE < _WINDOW * int(note.rate) or not np.isfinite(x).all():
            raise ValueError("expected at least 510 ms of finite mono floating-point audio")
        if np.ptp(x) == 0:
            raise ValueError("silent or invalid cello reference")
        pitch = int(note.pitch)
        fundamental = 440.0 * 2 ** ((pitch - 69) / 12)
        ref = _spectrum(resample_poly(x.astype(float), _RATE, int(note.rate)), fundamental)
        voice = Voice(fundamental, pitch, 1.4, note.velocity, dict(cello_string=note.string))
        pair = []
        for model in models:
            y = model.voice(voice, ctx, np.random.default_rng(42))
            candidate = _spectrum(y[7200 : 7200 + _WINDOW], fundamental)
            pair.append(np.mean(abs(candidate - ref)))
        errors.append(pair)
    if not errors:
        raise ValueError("expected at least one cello reference")
    return CelloBodyMatch(len(errors), *map(float, np.mean(errors, axis=0)))
