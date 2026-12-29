"""Public tuning analysis and open-string calibration."""
import numpy as np

from notes.engine.cello_contact import OPEN_PITCH
from notes.engine.tuning import KnownNoteTuning, known_note_tuning
from notes.engine.violin_bridge import NAMES, OPEN

__all__ = ["KnownNoteTuning", "fit_open_tuning", "known_note_tuning"]


def fit_open_tuning(instrument, takes, sr, *, start=.24, end=1.05, a4=440.):
    """Estimate four low-to-high open_tuning offsets from (string, audio) takes.

    Use steady isolated strings, aligned at bow contact. Require a reliable
    observation for every string. Pool repeated takes by median in cents.
    """
    if instrument == "violin":
        keys = dict(zip(NAMES, OPEN, strict=True))
    elif instrument == "cello":
        keys = OPEN_PITCH
    else:
        raise ValueError("expected violin or cello")
    values = {s: [] for s in keys}
    for name, audio in takes:
        if name not in keys:
            raise ValueError(f"unknown {instrument} string {name}")
        hz = a4*2.**((keys[name]-69)/12.)
        result = known_note_tuning(audio, sr, hz, start=start, end=end, harmonic_bandwidth=True)
        if result.reliable:
            values[name].append(float(1200.*np.log2(result.f0/hz)))
    missing = [s for s in values if not values[s]]
    if missing:
        raise ValueError(f"no reliable tuning for {', '.join(missing)}")
    return tuple(float(np.median(v)) for v in values.values())
