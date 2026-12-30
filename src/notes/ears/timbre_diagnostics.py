"""Directional timbre differences on paired notes or isolated hits."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from notes.ears.timbre import _aligned


@dataclass(frozen=True)
class TimbreSeparation:
    """Signed paired decisions. Positive scores identify the synthetic take."""

    scores: tuple[float, ...]
    cues: tuple[str | None, ...]
    correct: int
    reversed: int
    ties: int


def paired_timbre_test(pairs, groups, *, floor_db=1.0) -> TimbreSeparation:
    """Learn a direction of mismatch on all but one group at a time.

    Supply (recorded, rendered) signature pairs and one pitch or session
    label per pair. All takes from a held group stay out of both scaling
    and direction estimation. A group has one vote regardless of size.
    This is an acoustic diagnostic, not a listening-test probability.
    """
    pairs, groups = list(pairs), list(groups)
    if len(groups) != len(pairs) or len(set(groups)) < 4:
        raise ValueError("need matching pairs and at least four groups")
    if not np.isfinite(floor_db) or floor_db <= 0:
        raise ValueError("expected a positive finite scale floor")
    keys = sorted(pairs[0][0])
    if not keys or any(sorted(a) != keys or sorted(b) != keys for a, b in pairs):
        raise ValueError("expected matching nonempty signatures")
    delta = np.array([[float(b[k])-float(a[k]) for k in keys] for a, b in pairs])
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite signature difference")
    indices = {}
    for i, group in enumerate(groups):
        indices.setdefault(group, []).append(i)
    representatives = np.array([np.median(delta[idx], axis=0) for idx in indices.values()])
    scores = np.zeros(len(groups))
    cues = [None]*len(groups)
    for j, idx in enumerate(indices.values()):
        train = np.delete(representatives, j, axis=0)
        center = np.median(train, axis=0)
        scale = np.maximum(1.4826*np.median(abs(train-center), axis=0), floor_db)
        direction = center/scale
        norm = np.linalg.norm(direction)
        if not norm:
            continue
        scores[idx] = (delta[idx]/scale) @ (direction/norm)
        cue = keys[int(np.argmax(abs(direction)))]
        for i in idx:
            cues[i] = cue
    return TimbreSeparation(tuple(map(float, scores)), tuple(cues), int(sum(scores > 0)),
                            int(sum(scores < 0)), int(sum(scores == 0)))


def timbre_signature(audio: np.ndarray, rate: int, *, local: bool = False,
                     onset_sample: int | None = None) -> dict[str, float]:
    """Gain-invariant dB features of the first half second after onset.

    Use floating-point channels-first signals, resampled to the same rate
    for both members of a pair, with less than 200 ms of leading silence.
    References and renders must both contain the entire window.
    Pass onset_sample from a time-aligned clean channel to bypass automatic
    detection. Account for processing latency and any sample-rate change.
    By default, weight spectral fractions by segment energy relative to
    the strongest segment and floor at -35 dB. Use local=True to inspect
    quiet tails separately, down to -50 dB within each segment.
    """
    x = np.atleast_2d(audio)
    if not isinstance(rate, (int, np.integer)) or not 22050 <= rate <= 96000:
        raise ValueError("expected 22050 to 96000 Hz")
    if x.ndim != 2 or len(x) not in (1, 2) or x.dtype.kind != "f" or not np.isfinite(x).all():
        raise ValueError("expected finite mono or stereo floating point audio")
    x = _aligned(x.astype(float), int(rate), 0.5, reference=True, onset_sample=onset_sample)
    cuts = [0, round(0.08 * rate), round(0.25 * rate), x.shape[1]]
    levels = {}
    features = {}
    edges = [30, 120, 500, 2000, 5000, 9500]
    for name, a, b in zip(("attack", "body", "tail"), cuts[:-1], cuts[1:], strict=True):
        seg = x[:, a:b]
        levels[name] = float(10 * np.log10(max(1.0e-10, np.mean(seg**2))))
        window = np.hanning(b - a)
        transform = np.fft.rfft(seg * window, axis=-1)
        power = np.mean(abs(transform) ** 2, axis=0)
        indices = np.searchsorted(np.fft.rfftfreq(b - a, 1 / rate), edges)
        bands = np.diff(np.r_[0.0, np.cumsum(power)][indices])
        # Stop normalizing up the recording floor below -40 dB relative
        # to the early peak. Parseval for a one-sided windowed spectrum.
        floor = 1.0e-4 * (b - a) * np.sum(window**2) / 2
        relative = np.maximum(1.0e-5, bands / max(floor, bands.sum()))
        for lo, hi, energy in zip(edges[:-1], edges[1:], relative, strict=True):
            features[f"{name}/{lo}-{hi}"] = float(10 * np.log10(energy))
    if not local:
        peak = max(levels.values())
        for key in features:
            features[key] = max(-35., features[key] + (levels[key.partition("/")[0]] - peak))
    features["attack/body"] = levels["attack"] - levels["body"]
    features["tail/body"] = levels["tail"] - levels["body"]
    features["crest"] = float(10 * np.log10(np.max(np.mean(x * x, axis=0)) / np.mean(x * x)))
    return features


@dataclass(frozen=True)
class TimbreChange:
    """Equal-weight group comparisons. Negative changes indicate lower error."""

    groups: int
    before_db: float
    after_db: float
    change_db: float
    interval_db: tuple[float, float]
    improved: int
    identified_before: float
    identified_after: float
    feature_changes: dict[str, float]


def paired_timbre_change(triples, groups, *, seed=42, draws=4000):
    """Compare (recorded, baseline, candidate) signature triples by group.

    Use one label per pitch or original strike, shared across repeated renders.
    Average within groups before bootstrapping paired changes in absolute
    feature error. The percentile interval covers variation across groups
    only. Identification is a separate leave-group-out diagnostic for each
    version, with ties worth half a point. It is not a listener score.
    """
    triples, groups = list(triples), list(groups)
    if type(draws) is not int or draws < 100:
        raise ValueError("need at least 100 bootstrap draws")
    if len(triples) != len(groups) or len(set(groups)) < 4:
        raise ValueError("need matching triples and at least four groups")
    names = sorted(triples[0][0])
    index = {}
    for i, group in enumerate(groups):
        index.setdefault(group, []).append(i)

    def average(values):
        return np.asarray([values[ids].mean(axis=0) for ids in index.values()])

    errors, identified = [], []
    for column in (0, 1):
        pairs = [(r, (old, new)[column]) for r, old, new in triples]
        decision = paired_timbre_test(pairs, groups)
        scores = np.asarray(decision.scores)
        identified.append(float(average((np.sign(scores)+1.)*.5).mean()))
        error = np.array([[abs(float(y[k])-float(x[k])) for k in names] for x, y in pairs])
        errors.append(average(error))
    before, after = errors
    delta = (after-before).mean(axis=1)
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(draws)
    for i in range(0, draws, 128):
        bootstrap[i:i+128] = rng.choice(delta, (min(128, draws-i), len(delta))).mean(axis=1)
    lo, hi = np.percentile(bootstrap, [2.5, 97.5])
    changes = dict(zip(names, (after-before).mean(axis=0).tolist(), strict=True))
    return TimbreChange(len(index), float(before.mean()), float(after.mean()), float(delta.mean()),
                        (float(lo), float(hi)), int((delta < 0.).sum()), *identified, changes)


@dataclass(frozen=True)
class TimbreDiagnosis:
    feature: str | None
    fit_db: float
    held_db: float
    confirmed: int
    reversed: int
    inconclusive: int


def diagnose_timbre(
    fit: Mapping[str, tuple[Mapping[str, float], Mapping[str, float]]],
    held: Mapping[str, tuple[Mapping[str, float], Mapping[str, float]]],
    *,
    margin_db: float = 1.0,
) -> TimbreDiagnosis:
    """Choose one signed diagnostic on fit pairs and check it unchanged on held pairs.

    Supply (reference, synthetic) signatures. Split by key or recording session
    before calling. Positive means louder or more prominent in the synthesis.
    Require at least 75% agreement beyond the margin, then prefer more votes,
    then larger median difference. This is not a human listening score.
    """
    if len(fit) < 3 or not held or set(fit).intersection(held):
        raise ValueError("need three fitting cases and a disjoint nonempty check set")
    if not np.isfinite(margin_db) or margin_db <= 0.0:
        raise ValueError("expected a positive finite dB margin")
    names = sorted(next(iter(fit.values()))[0])
    if not names:
        raise ValueError("missing features")

    def differences(pairs):
        values = []
        for ref, syn in pairs.values():
            if sorted(ref) != names or sorted(syn) != names:
                raise ValueError("inconsistent features")
            values.append([float(syn[k]) - float(ref[k]) for k in names])
        x = np.asarray(values)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite difference")
        return x

    train = differences(fit)
    test = differences(held)
    center = np.median(train, axis=0)
    votes = np.sum(train * np.sign(center) >= margin_db, axis=0)
    best = max(range(len(names)), key=lambda j: (votes[j], abs(center[j])))
    if votes[best] < 0.75 * len(fit):
        return TimbreDiagnosis(None, 0.0, 0.0, 0, 0, len(held))
    delta = test[:, best] * np.sign(center[best])
    return TimbreDiagnosis(
        names[best],
        float(center[best]),
        float(np.median(test[:, best])),
        int(sum(delta >= margin_db)),
        int(sum(delta <= -margin_db)),
        int(sum(abs(delta) < margin_db)),
    )
