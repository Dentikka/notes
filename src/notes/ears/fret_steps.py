"""Locate repeated fret-change exercises on an isolated guitar string."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly

from notes.ears.pick_envelopes import fit_fret_level
from notes.ears.transcribe import pitch_track


@dataclass(frozen=True)
class FretStep:
    change: float
    pitch: int
    fret_level_db: float
    interval: int = 1


def fit_hammer_level(steps):
    """Estimate SteelGuitar.hammer_on_db from ascending drills at equal touch.

    Pool repetitions by destination pitch to avoid weighting one fret
    more heavily just because the player repeated it more often.
    """
    groups = {}
    for step in steps:
        if not isinstance(step, FretStep) or step.interval <= 0 or not -24 <= step.fret_level_db <= 6:
            raise ValueError("expected ascending fret steps")
        groups.setdefault(step.pitch, []).append(step.fret_level_db)
    if len(groups) < 3:
        raise ValueError("expected at least three destination pitches")
    return float(np.median([np.median(group) for group in groups.values()]))


def fret_steps(audio, sr, *, step=1, open_pitch=64):
    """Estimate destination time, MIDI pitch and relative level in a one-string drill.

    Supply a signed interval and tuning. A match needs stable pitches on
    either side and at least 260 ms between exercises. Times are on a
    2 ms grid. Pitch changes alone cannot identify the playing technique.
    """
    if type(sr) is not int or not 12000 <= sr <= 192000:
        raise ValueError("invalid sample rate")
    if type(step) is not int or not 1 <= abs(step) <= 5:
        raise ValueError("expected a signed interval of 1..5 frets")
    if type(open_pitch) is not int or not 40 <= open_pitch <= 64:
        raise ValueError("expected open MIDI pitch 40..64")
    x = np.asarray(audio, dtype=float)
    if x.ndim != 1 or len(x) < .25*sr or not np.isfinite(x).all():
        raise ValueError("expected finite mono guitar audio")
    y = resample_poly(x, 12000, sr)
    track = pitch_track(y, 12000, min(100., 395.*2**((open_pitch-69)/12)), 1200.,
                        hop=24, threshold=.25, floor_db=32)
    keys = 69+12*np.log2(track.f0/440.)
    result = []
    last = -130
    for i in np.flatnonzero(np.isfinite(keys)):
        if i < 36 or i+80 >= len(keys) or i-last < 130:
            continue
        key = round(float(keys[i]))
        if (abs(keys[i]-key) > .32 or not open_pitch <= key <= open_pitch+20
                or not open_pitch <= key-step <= open_pitch+20):
            continue
        before = keys[i-30:i-6]
        after = keys[i+7:i+56]
        if np.mean(abs(before-key+step) < .35) < .75 or np.mean(abs(after-key) < .35) < .8:
            continue
        change = float(track.t[i])
        result.append(FretStep(change, key, fit_fret_level(y, 12000, change), step))
        last = i
    return tuple(result)
