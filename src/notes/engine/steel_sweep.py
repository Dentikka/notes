"""The contact and soundboard response of a steel string during a strum."""

import numpy as np

from notes.engine.dsp import filt
from notes.guitar_stroke import STROKES


def response(y, sr, gesture, softness=0.):
    """Brief rise of the body after the direct pick sound, then a darker tail."""
    if not isinstance(gesture, str) or gesture not in STROKES:
        raise ValueError("unknown strum_touch")
    if not len(y):
        return y
    profile = STROKES[gesture]
    t = np.arange(len(y)) / sr
    down = gesture.endswith("down")
    body = profile.bloom_db
    bloom = body * (np.exp(-t / 0.134) - 0.26) - (body + 4.0) * np.exp(-t / 0.024)
    # Restore a little of the low-frequency tail after the short pressure
    # maximum. Keep the extra loss of a short return stroke.
    recovery = -np.expm1(-np.maximum(t - 0.27, 0.0) / 0.80)
    bloom += (0.21 if down else 0.12) * body * recovery
    if gesture == "quick_up":
        bloom -= 1.65 * (1.0 - np.exp(-t / 0.23)) * np.exp(-t / 1.65)
    # A shallow dip between the lower soundboard resonances and pick attack.
    y = filt(y, "peak", 735.0, sr, 1.35, -3.8)
    dark = filt(y, "peak", min(3540.0, sr * 0.37), sr, 0.89, -4.4)
    # Mix shelving responses, keeping the low register at unity.
    start = profile.edge_db
    hiss = 7.5 if down else -1.7
    treble = profile.late_db + (start - profile.late_db) * np.exp(-t / 0.45) + hiss * np.exp(-t / 0.028)
    if not down:
        # A stronger roll-off on the return stroke starts below the pick scrape.
        dark = filt(dark, "highshelf", min(1200.0, sr * 0.26), sr, 0.72, -2.0 if gesture == "brush_up" else -0.75)
    # Keep the initial scrape. The upper modes settle into the darker
    # soundboard response over the next 160 ms.
    y = y + (dark - y) * np.minimum(1.0, t / .16)
    shelf = filt(y, "highshelf", min(1390.0, sr * 0.28), sr, 0.71, 6.0)
    if softness:
        # A soft brush reduces pick scrape more on the bass-first pass.
        # Keep the late response and existing return stroke distinct.
        depth = 14. if down else 3.
        body_time = np.clip((t-.015)/.18, 0., 1.)
        treble -= softness*depth*(1.-body_time)**2
    return (y + (shelf - y) * np.expm1(treble * np.log(10.0) / 20.0)) * np.exp(bloom * np.log(10.0) / 20.0)
