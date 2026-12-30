"""Calibrate bowed-string attack and body controls on a few complete strokes."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import resample_poly, welch

from notes.ears.timbre import TimbreProbe
from notes.ears.timbre_diagnostics import timbre_signature
from notes.engine.instruments.orchestral import Cello, Violin
from notes.engine.mixer import render_score
from notes.lang.song import Song, Track


def fit_violin_air(notes, sr, *, previews=None):
    """Estimate a concert violin's air_mode, or () without a consistent peak.

    Pass (MIDI key, velocity, mono sustain) triples at four or more different
    pitches above C#5, with at least half a second of stable tone. The low
    resonance must remain prominent across keys. No audio or phase is stored.
    Pass matching mono preview sustains in the same order to subtract
    existing low-band power. Skip the mode unless the median deficit
    across keys is at least 3 dB.
    """
    if type(sr) is not int or not 16000 <= sr <= 192000:
        raise ValueError("expected sample rate between 16 and 192 kHz")

    def spectrum(audio):
        x = np.asarray(audio, dtype=float)
        if x.ndim != 1 or len(x) < sr//2 or not np.isfinite(x).all():
            raise ValueError("expected at least 500 ms of finite mono sustain")
        f, power = welch(x, sr, nperseg=round(.25*sr))
        main = power[(f >= 500) & (f < 7500)].sum()
        if main < 1.e-14:
            raise ValueError("silent violin sustain")
        return power[f < 500]/main

    groups = {}
    notes = list(notes)
    comparison = [None]*len(notes) if previews is None else previews
    for (key, velocity, audio), preview in zip(notes, comparison, strict=True):
        if (type(key) is not int or not 74 <= key <= 105 or type(velocity) not in (int, float)
                or not 0 < velocity <= 1):
            raise ValueError("expected high violin notes with velocity")
        p = spectrum(audio)
        floor = np.zeros_like(p) if previews is None else spectrum(preview)
        groups.setdefault(key, []).append((velocity, p, floor))
    if len(groups) < 4:
        raise ValueError("expected at least four distinct pitches")
    f = np.fft.rfftfreq(round(.25*sr), 1./sr)
    axis = f[f < 500]
    spectra = np.array([np.median([p for _, p, _ in takes], axis=0) for takes in groups.values()])
    db = 10.*np.log10(spectra+1.e-18)
    center = np.median(db, axis=0)
    region = (axis >= 220) & (axis <= 360)
    peak = np.flatnonzero(region)[np.argmax(center[region])]
    distance = abs(axis-axis[peak])
    near = distance <= 8.
    sides = (distance >= 36.) & (distance <= 60.)
    background = np.maximum(np.median(db[:, sides & (axis < axis[peak])], axis=1),
                            np.median(db[:, sides & (axis > axis[peak])], axis=1))
    contrast = np.median(db[:, near], axis=1)-background
    if np.mean(contrast >= 6.) < .75:
        return ()
    # Match the half-power width of two cascaded bandpass sections.
    half = center[peak]-3.
    left = right = peak
    while left > 0 and center[left-1] >= half:
        left -= 1
    while right+1 < len(axis) and center[right+1] >= half:
        right += 1
    width = axis[right]-axis[left]+axis[1]
    q = np.clip(np.sqrt(np.sqrt(2.)-1.)*axis[peak]/width, 4., 35.)
    estimates = []
    gaps = []
    for takes in groups.values():
        target = np.array([p[distance <= 36.].sum() for _, p, _ in takes])
        existing = np.array([p[distance <= 36.].sum() for _, _, p in takes])
        gaps.append(np.median(10.*np.log10((target+1.e-18)/(existing+1.e-18))))
        levels = 10.*np.log10(np.maximum(1.e-6, target-existing))
        velocities = np.asarray([v for v, _, _ in takes])
        anchors = np.unique(velocities)
        estimates.append(np.interp([.35, .9], anchors, [np.median(levels[velocities == v]) for v in anchors]))
    soft, loud = np.median(estimates, axis=0)
    if max(soft, loud) < -50. or np.median(gaps) < 3.:
        return ()
    return tuple(map(float, (axis[peak], q, np.clip(soft, -60., -12.), np.clip(loud, -60., -12.))))


@dataclass(frozen=True)
class BowMatch:
    """Numeric preset and in-sample errors, without reference audio."""

    instrument: Cello | Violin
    pitches: tuple[float, ...]
    baseline_db: float
    fitted_db: float
    improved: int


def _candidates(source):
    yield source
    if isinstance(source, Violin) and source.violin_model == 'concert':
        for colour in (0., .5, 1.):
            for rise in (0., .5, 1.):
                yield replace(source, violin_color=colour, pressure_rise=rise)
    elif isinstance(source, Cello) and source.bow_onset:
        for relative in (True, False):
            for build in (0., .5, 1.):
                yield replace(source, relative_strings=relative, bow_build=build)
    else:
        raise ValueError("use a concert violin or a cello with bow_onset")


def _features(audio):
    signature = timbre_signature(audio, 24000)
    return np.array([v for k, v in signature.items() if k not in ('attack/body', 'tail/body')])


def _select(errors):
    """Require a majority of improved keys even after omitting any one key."""
    baseline = errors[:, :1]
    wins = (errors < baseline).sum(axis=0)
    eligible = wins-1 > (len(errors)-1)/2.
    eligible[0] = True
    # Charge each candidate its worst mean when any one pitch is left out.
    delta = errors-baseline
    cost = (delta.sum(axis=0)-delta.min(axis=0))/(len(errors)-1)
    return int(np.argmin(np.where(eligible, cost, np.inf)))


def fit_bow_voice(source: Cello | Violin, probes: Iterable[TimbreProbe], *, seed=42) -> BowMatch:
    """Choose one preset for a single instrument, player and microphone.

    Supply at least four distinct pitches. Each probe must contain a single
    unbound, sustained note and a recording including its attack, with at
    least 500 ms after onset. Specify the string on the note when known.
    For cello, use cello_string='auto' or explicit strings to compare body
    colour. Keep a separate set of pitches for evaluation. This compares
    16 early timbre features and leaves vibrato and release untouched.
    """
    models = []
    for model in _candidates(source):
        if model not in models:
            models.append(model)
    groups = {}
    for probe in probes:
        if not isinstance(probe, TimbreProbe) or not isinstance(probe.rate, (int, np.integer)) or not (
                22050 <= probe.rate <= 192000):
            raise ValueError("expected TimbreProbe audio at 22050–192000 Hz")
        audio = np.atleast_2d(probe.audio)
        if audio.ndim != 2 or len(audio) not in (1, 2) or audio.dtype.kind != 'f' or not np.isfinite(audio).all():
            raise ValueError("expected finite floating point mono or stereo audio")
        reference = _features(resample_poly(audio.astype(float), 24000, int(probe.rate), axis=1))
        score = Song(Track("probe", source, gain=-28.)(probe.note), bpm=60, seed=seed,
                     sample_rate=24000, loudness=None).compile()
        if len(score.events) != 1:
            raise ValueError("expected one note per probe")
        event = score.events[0]
        if (not event.pitched or event.time or event.dur < .5 or not event.vel or event.param('legato')
                or any(event.param(k) is not None for k in ('pressure_rise', 'bow_build', 'violin_color'))):
            raise ValueError("expected a sustained attack without overrides")
        groups.setdefault(event.pitch, []).append((score, reference))
    if len(groups) < 4:
        raise ValueError("need four distinct pitches")

    def error(score, reference, model):
        track = replace(score.track("probe"), instrument=model.to_spec())
        result = render_score(replace(score, tracks=(track,)), workers=1)
        if result.stats['limiter_db']:
            raise ValueError("limited calibration render")
        return np.mean(abs(_features(result.audio)-reference))

    pitches = tuple(sorted(groups))
    errors = np.array([np.mean([[error(s, ref, m) for m in models] for s, ref in groups[k]], axis=0)
                       for k in pitches])
    best = _select(errors)
    return BowMatch(models[best], pitches, float(errors[:, 0].mean()), float(errors[:, best].mean()),
                    int((errors[:, best] < errors[:, 0]).sum()))
