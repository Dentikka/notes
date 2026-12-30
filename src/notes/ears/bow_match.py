"""Calibrate bowed-string attack and body controls on a few complete strokes."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from scipy.signal import resample_poly

from notes.ears.timbre import TimbreProbe
from notes.ears.timbre_diagnostics import timbre_signature
from notes.engine.instruments.orchestral import Cello, Violin
from notes.engine.mixer import render_score
from notes.lang.song import Song, Track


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
