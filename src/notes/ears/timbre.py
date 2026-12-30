"""Rank procedural instruments on the same isolated notes or drum hits."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from notes.engine.base import Instrument
from notes.engine.mixer import render_score
from notes.lang.music import Music, Rest
from notes.lang.song import Song, Track


@dataclass(frozen=True)
class TimbreProbe:
    """One note or hit at 60 bpm (durations in seconds) and its reference.

    Supply mono or channels-first floating-point audio including the attack.
    Keep leading silence under 200 ms. The recording must cover the selected
    span after onset. With remove_dc, center each channel before onset
    detection. No audio or measured phase enters the renderer.
    """

    note: Music
    audio: np.ndarray
    rate: int
    span: float = 1.0
    remove_dc: bool = False


@dataclass(frozen=True)
class TimbreError:
    attack_db: float
    body_db: float
    tail_db: float
    envelope_db: float

    @property
    def loss(self):
        return (self.attack_db + self.body_db + self.tail_db + self.envelope_db) / 4.0


@dataclass(frozen=True)
class TimbreRanking:
    best: str
    means: dict[str, TimbreError]
    cases: dict[str, dict[str, TimbreError]]

    def without_each(self) -> dict[str, str]:
        """Map each omitted probe to the winner on the remaining cases, without rerendering."""
        if len(self.cases) < 2:
            return {}
        return {
            omit: min(
                self.means,
                key=lambda name, skip=omit: sum(row[name].loss for key, row in self.cases.items() if key != skip),
            )
            for omit in self.cases
        }


def _attack_rms(x, rate):
    # Find the first 2 ms block within 26 dB of the early peak. Do not
    # collapse stereo to mono; the microphones can have opposite polarity.
    step = round(0.002 * rate)
    blocks = min(x.shape[1] // step, 150)
    if not blocks:
        raise ValueError("missing attack")
    rms = np.sqrt(np.mean(x[:, : blocks * step].reshape(len(x), blocks, step) ** 2, axis=(0, 2)))
    if not np.isfinite(rms).all() or rms.max() <= 0:
        raise ValueError("silent or invalid attack")
    return rms, step


def _center(x, remove_dc):
    if type(remove_dc) is not bool:
        raise ValueError("remove_dc must be boolean")
    if not remove_dc:
        return x
    if not x.size or not np.isfinite(x).all():
        raise ValueError("silent or invalid attack")
    # Subtract a sample first so a constant channel becomes exactly silent.
    shifted = x.astype(float, copy=False) - x[:, :1]
    return shifted - shifted.mean(axis=1, keepdims=True)


def timbre_onset(audio, rate, *, fraction=.05, remove_dc=False):
    """First 2 ms block reaching a fraction of peak RMS over the initial 300 ms.

    For a noisy effects chain, pass the clean recording here and reuse the
    returned sample index on the time-aligned processed signal.
    Set remove_dc for a constant recording offset on isolated notes.
    """
    x = np.atleast_2d(audio)
    if (not isinstance(rate, (int, np.integer)) or not 22050 <= rate <= 96000 or
            type(fraction) not in (int, float) or not 0 < fraction <= 1):
        raise ValueError("invalid onset rate or threshold")
    if x.ndim != 2 or len(x) not in (1, 2) or x.dtype.kind != 'f':
        raise ValueError("expected mono or stereo floating point audio")
    rms, step = _attack_rms(_center(x.astype(float), remove_dc), rate)
    return int(np.argmax(rms >= fraction*rms.max()))*step


def _aligned(x, rate, span, *, reference, onset_sample=None, remove_dc=False):
    x = _center(x, remove_dc)
    if onset_sample is not None:
        if (isinstance(onset_sample, (bool, np.bool_)) or not isinstance(onset_sample, (int, np.integer))
                or not 0 <= onset_sample < x.shape[1]):
            raise ValueError("invalid onset_sample")
        x = x[:, int(onset_sample):]
    rms, step = _attack_rms(x, rate)
    start = int(np.argmax(rms >= 0.05 * rms.max())) * step if onset_sample is None else 0
    n = round(rate * span)
    block = x[:, start : start + n]
    if block.shape[1] < n:
        if reference:
            raise ValueError("reference too short for the requested span after onset")
        block = np.pad(block, ((0, 0), (0, n - block.shape[1])))
    return block / rms.max()


def _describe(x, rate, span, cutoff, *, reference):
    x = _aligned(x, rate, span, reference=reference)
    edges = np.geomspace(30.0, cutoff, 31)
    # Keep the first four windows fixed and subdivide long sustains.
    cuts = [0.0, 0.025, 0.080, 0.16, 0.25]
    cuts.extend(t for t in (0.5, 1.0, 1.5, 2.0, 3.0) if t + 0.05 < span)
    cuts.append(span)
    spectra = []
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        seg = x[:, round(rate * lo) : round(rate * hi)]
        n = 1 << (max(round(0.25 * rate), seg.shape[1]) - 1).bit_length()
        fft = np.fft.rfft(seg * np.hanning(seg.shape[1]), n, axis=-1)
        p = np.mean(abs(fft) ** 2, axis=0)
        idx = np.searchsorted(np.fft.rfftfreq(n, 1 / rate), edges)
        bands = np.diff(np.r_[0.0, np.cumsum(p)][idx])
        spectra.append(10 * np.log10(np.maximum(1.0e-5, bands / max(bands.sum(), 1.0e-30))))
    # One common gain per note, never normalize the envelope frame by frame.
    blocks = np.array_split(x, round(span / 0.01), axis=1)
    energy = np.array([np.mean(block**2) for block in blocks])
    env = 10 * np.log10(np.maximum(1.0e-6, energy / max(energy[:25].max(), 1.0e-30)))
    return np.array(spectra), env


def _error(a, b):
    diff = abs(a[0] - b[0])
    return TimbreError(*(float(v.mean()) for v in (diff[:2], diff[2:4], diff[4:], abs(a[1] - b[1]))))


def rank_instruments(
    candidates: Mapping[str, Instrument], probes: Mapping[str, TimbreProbe], *, rate: int = 24000, seed: int = 42
) -> TimbreRanking:
    """Compare equal-weight cases and select the lowest mean loss.

    Attack (0-80 ms), body (80-250 ms) and tail spectra are normalized
    independently. The fourth term measures the level trajectory. A score
    is a relative diagnostic, not a perceptual rating. Use separate notes
    for selection and validation. The first candidate breaks ties.
    """
    if not candidates or not probes:
        raise ValueError("expected candidates and probes")
    if not isinstance(rate, int) or not 16000 <= rate <= 96000:
        raise ValueError("invalid analysis rate")
    cases = {}
    for key, case in probes.items():
        if not isinstance(case.rate, (int, np.integer)) or not 8000 <= case.rate <= 192000:
            raise ValueError(f"{key}: invalid sample rate")
        if isinstance(case.span, bool) or not isinstance(case.span, (int, float)) or not 0.32 <= case.span <= 4.0:
            raise ValueError(f"{key}: span must be 0.32 to 4 seconds")
        x = np.atleast_2d(case.audio)
        if x.ndim != 2 or len(x) not in (1, 2) or not x.size or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError(f"{key}: expected finite mono or stereo floating-point audio")
        if not isinstance(case.note, Music):
            raise TypeError(f"{key}: expected one note or hit")
        # Compare over the common bandwidth even if the recording is upsampled.
        cutoff = min(12000.0, 0.46 * min(rate, int(case.rate)))
        centered = _center(x.astype(float), case.remove_dc)
        ref = _describe(resample_poly(centered, rate, int(case.rate), axis=1),
                        rate, case.span, cutoff, reference=True)
        cases[key] = {}
        for name, instrument in candidates.items():
            track = Track("probe", instrument, gain=-24.0)
            lead = max(0.1, instrument.lead_time())
            score = Song(track(Rest(lead) + case.note), bpm=60, sample_rate=rate, seed=seed, loudness=None).compile()
            if len(score.events) != 1 or score.events[0].track != "probe":
                raise ValueError(f"{key}: expected exactly one unbound note or hit")
            result = render_score(score)
            if result.stats["limiter_db"]:
                raise ValueError(f"{name}/{key}: master limiting would bias the comparison")
            candidate = _describe(_center(result.audio, case.remove_dc), rate, case.span, cutoff, reference=False)
            cases[key][name] = _error(ref, candidate)
    means = {
        name: TimbreError(
            *(
                float(np.mean([getattr(row[name], field) for row in cases.values()]))
                for field in TimbreError.__annotations__
            )
        )
        for name in candidates
    }
    return TimbreRanking(min(means, key=lambda name: means[name].loss), means, cases)
