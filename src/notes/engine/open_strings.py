"""Sympathetic motion in idle strings, upstream of the pickup, drive and room.

Each open string is driven by the track through a bridge. A short impulse
models the kick at release and a weak continuous feed favours unisons.
The open modes are unavailable from the moment a string is stopped until
the corresponding note and release have ended. No sampled impulse, recorded
phase, power-line noise or always-running excitation enters this model.
"""

from __future__ import annotations

from bisect import bisect_right

import numpy as np
from scipy.signal import lfilter

from notes.engine import electric_bridge
from notes.engine.bass import OPEN as BASS
from notes.engine.coil import OPEN as GUITAR

# Effective attack dB relative to the pluck and decay T60 in seconds.
# Quiet string-number profiles from isolated single notes, not a physical
# identification of bridge impedances. See tools/open_string_audit.py.
PROFILES = {
    "bass_guitar": ((-58.0, 1.4), (-52.0, 1.7), (-46.0, 2.4), (-37.0, 2.8)),
    "single_coil_guitar": ((-69.0, 1.1), (-62.0, 1.45), (-66.0, 1.5), (-60.0, 1.65), (-54.0, 1.8), (-49.0, 2.0)),
    "steel_guitar": ((-68.0, 1.15), (-62.0, 1.3), (-55.0, 1.45), (-55.0, 1.55), (-49.0, 1.6), (-55.0, 1.85)),
    "classical_guitar": ((-59., .85), (-56., .92), (-52., 1.), (-52., 1.12), (-49., 1.23), (-48., 1.34)),
}
# The first three modes have the strongest independent signatures in the tails.
MODES = ((1, 1.0, 1.0), (2, 0.38, 0.78), (3, 0.23, 0.62))


def validate_sympathetic(model):
    value = model.sympathetic
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (float, int, np.floating, np.integer))
        or not 0 <= value <= 3
    ):
        raise ValueError("sympathetic must be finite in [0, 3]")
    object.__setattr__(model, "sympathetic", float(value))


def extra_tail(model):
    if getattr(model, "spec_type", None) not in PROFILES or not model.sympathetic:
        return 0.0
    if getattr(model,"sympathetic_model",None)=="extended":
        return 4.9
    return max(profile[1] for profile in PROFILES[model.spec_type])


def _free(blocked, n):
    start = 0
    for a, b in sorted(blocked):
        if a > start:
            yield start, a
        start = max(start, b)
    if start < n:
        yield start, n


def _wire(e, tuning):
    played = e.param("string")
    if played is None:
        played = next((k for k, p in enumerate(tuning, 1) if p <= e.pitch), len(tuning))
    if type(played) is not int or not 1 <= played <= len(tuning):
        raise ValueError(f"string must be an integer from 1 to {len(tuning)}")
    return played


def _damp(e, tuning):
    damp = e.param("damp_strings", ())
    if not isinstance(damp, (tuple, list)) or any(type(k) is not int or not 1 <= k <= len(tuning) for k in damp):
        raise ValueError(f"damp_strings must be a sequence of string numbers 1..{len(tuning)}")
    return damp


def hand_stops(model, events, cuts):
    """Apply explicit hand stops to previous notes, even with no sympathetic return."""
    if getattr(model, "spec_type", None) not in PROFILES:
        return
    tuning = BASS if model.spec_type == "bass_guitar" else GUITAR
    touches = {}
    for event in events:
        for wire in _damp(event, tuning):
            touches.setdefault(wire, []).append(event.time)
    if not touches:
        return
    for points in touches.values():
        points.sort()
    for i, event in enumerate(events):
        points = touches.get(_wire(event, tuning), ())
        j = bisect_right(points, event.time)
        if j < len(points) and (i not in cuts or points[j] < cuts[i]):
            cuts[i] = points[j]


def _blocked(events, tempo, model, ctx, offset, n, cuts, held=()):
    tuning = BASS if model.spec_type == "bass_guitar" else GUITAR
    spans = [[] for _ in tuning]
    for i, e in enumerate(events):
        played = _wire(e, tuning)
        damp = _damp(e, tuning)
        start = max(0, ctx.samples(tempo.seconds(e.time)) - offset)
        stop = ctx.samples(tempo.seconds(e.end)) - offset + ctx.samples(model.release)
        if e.param("palm_span") is not None and model.spec_type == "single_coil_guitar":
            span = model.sounding_gate(dict(e.params), 0.)
            stop = start + ctx.samples(span) + ctx.samples(model.release)
        if i in cuts:
            cut = ctx.samples(tempo.seconds(cuts[i])) - offset
            stop = cut if i in held else min(stop, cut)
        for wire in (played, *damp):
            spans[wire - 1].append((min(n, start), min(n, max(start + 1, stop))))
    return tuning, spans


def _ring(drive, hit, hz, sr, t60, strength):
    """Causal damped sine. The driven gain is bounded as the pole approaches unity."""
    angle = 2 * np.pi * hz / sr
    radius = np.exp(-np.log(1000.0) / (sr * t60))
    # Peak response to a sustained matching tone is about -27 dB at
    # nominal coupling. A discrete pluck gives a much weaker initial kick.
    force = drive * (0.088 * (1.0 - radius)) + hit * strength
    return lfilter([0.0, radius * np.sin(angle)], [1.0, -2.0 * radius * np.cos(angle), radius * radius], force)


class OpenStrings:
    def __init__(self, model, events, tempo, ctx, n, offset, cuts, held=()):
        self.model = model
        self.ctx = ctx
        self.tuning, self.spans = _blocked(events, tempo, model, ctx, offset, n, cuts, held)
        self.hit = np.zeros(n)
        self.contacts = [] if getattr(model, "sympathetic_model", None) == "extended" else None

    def excite(self, start, wave, legato, event=None):
        if not legato and len(wave):
            # One excitation for each actual pluck after dynamics and
            # same-string cuts. Zero velocity and silent inputs stay silent.
            first = wave[: max(1, self.ctx.samples(0.04))]
            rms = float(np.sqrt(np.mean(first**2)))
            if self.contacts is not None:
                if event is None:
                    raise ValueError("extended sympathetic response needs the pluck event")
                self.contacts.append((start, _wire(event,self.tuning)-1, rms))
            else:
                self.hit[start] += rms

    def render(self, drive):
        sr = self.ctx.sr
        profile = PROFILES[self.model.spec_type]
        out = np.zeros_like(drive)
        for wire, (midi, blocked, (db, decay)) in enumerate(zip(self.tuning, self.spans, profile, strict=True)):
            f = self.ctx.a4 * 2.0 ** ((midi - 69) / 12.0)
            if self.contacts is None:
                hits = self.hit
                stiffness = getattr(self.model, "open_stiffness", ())
                b = stiffness[wire] if stiffness else 0.
                modes = [(f*h*np.sqrt((1.+b*h*h)/(1.+b)), decay*life, 10.0**(db/20.), weight)
                         for h, weight, life in MODES]
            else:
                wide = self.model.voicing == "wide"
                hits = electric_bridge.excitation(self.contacts, wire, len(drive), wide)
                # The fitted hit levels already include the modal weights.
                # Only the weaker continuous feed follows the order taper.
                modes = [(hz, life, level / weight, weight)
                         for hz, life, level, weight in electric_bridge.modes(wire, f, wide)]
            for start, end in _free(blocked, len(drive)):
                if end - start < 2:
                    continue
                piece = drive[start:end]
                hit = hits[start:end]
                if not hit.any() and not piece.any():
                    continue
                signal = np.zeros(len(piece))
                for hz, lifetime, strength, weight in modes:
                    if hz > 0.44 * sr:
                        continue
                    signal += weight * _ring(piece, hit, hz, sr, lifetime, strength)
                count = min(self.ctx.samples(0.004), len(signal))
                if count:
                    signal[-count:] *= np.linspace(1.0, 0.0, count)
                out[start:end] += signal
        return out * self.model.sympathetic
