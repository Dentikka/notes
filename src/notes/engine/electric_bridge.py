"""Motion of unplayed strings coupled through an electric guitar bridge.

Effective levels estimated from isolated IDMT-GTR2 strokes in ToneTwist
AFx by Marco Comunità, CC BY-NC 4.0. High E is first in both tables.
No recorded phases, responses or persistent electrical noise.
"""

from __future__ import annotations

import numpy as np

from notes.engine.coil import OPEN, STIFFNESS

# dB relative to pluck RMS, rows = idle wire, columns = partial order.
_ROUND = (
    (-70.8, -60.8, -80.1, -72.3, -74.0, -75.8, -76.5, -77.0, -77.5, -78.0),
    (-66.1, -71.9, -70.4, -78.0, -68.1, -74.2, -68.9, -75.1, -75.6, -76.1),
    (-60.9, -63.4, -80.4, -72.9, -74.7, -75.1, -74.9, -74.0, -65.0, -74.2),
    (-62.3, -62.9, -65.0, -67.4, -70.6, -72.2, -82.1, -77.9, -75.6, -74.9),
    (-62.4, -60.2, -62.5, -56.9, -67.4, -67.2, -78.0, -75.3, -69.4, -73.8),
    (-58.3, -57.5, -63.3, -57.9, -64.2, -71.2, -76.9, -67.8, -67.6, -69.3),
)
_WIDE = (
    (-72.5, -77.1, -72.8, -75.3, -75.0, -75.8, -76.5, -77.0, -77.5, -78.0),
    (-60.4, -69.2, -73.0, -61.2, -68.3, -73.8, -75.3, -75.1, -75.6, -76.1),
    (-66.2, -69.1, -72.4, -72.2, -71.5, -70.3, -71.9, -67.1, -67.2, -74.2),
    (-69.6, -65.9, -68.2, -69.3, -67.1, -71.3, -67.6, -69.2, -68.9, -70.0),
    (-66.8, -64.3, -67.9, -63.9, -64.9, -69.0, -66.2, -67.7, -68.1, -69.4),
    (-58.5, -56.9, -55.3, -53.4, -58.3, -57.1, -57.9, -60.8, -65.2, -65.1),
)

# Coupling corrections in dB. Rows = plucked wire, columns = idle wire.
_ROUND_LINK = (
    (0.0, -0.6, 0.7, 12.0, 9.7, -5.6),
    (0.4, 0.0, -9.4, -3.9, 3.2, 2.2),
    (-1.5, -2.8, 0.0, -7.6, -0.1, 1.0),
    (2.1, 0.3, -8.2, 0.0, -6.5, 1.7),
    (0.1, 0.6, 0.8, -3.7, 0.0, -8.1),
    (-0.5, 2.6, 0.1, -3.8, -6.3, 0.0),
)
_WIDE_LINK = (
    (0.0, 1.1, 1.9, 12.0, 11.9, -2.4),
    (0.2, 0.0, -1.9, 3.7, 8.3, 5.6),
    (-0.5, 0.3, 0.0, -4.2, 1.8, 5.6),
    (0.0, 1.0, -1.5, 0.0, -7.8, 12.0),
    (-1.1, -1.8, -0.4, -3.9, 0.0, -12.0),
    (-1.1, 1.1, 3.2, 0.4, -4.8, 0.0),
)


def modes(wire, base, wide):
    """Weakly dispersive modes within the fitted range of the open string."""
    levels = (_WIDE if wide else _ROUND)[wire]
    b = STIFFNESS[wire]
    for h, db in enumerate(levels, 1):
        ratio = h * np.sqrt((1.0 + b * h * h) / (1.0 + b))
        # The fitting range ends at 1850 Hz in standard tuning.
        if 440.0 * 2 ** ((OPEN[wire] - 69) / 12.0) * ratio > 1850.0:
            break
        decay = (3.3 + 0.32 * wire) / (1.0 + 0.065 * (h - 1))
        sign = 1.0 if h % 2 else -1.0
        yield base * ratio, decay, sign * 10 ** (db / 20.0), 1.0 / np.sqrt(h)


def excitation(hits, wire, n, wide):
    links = _WIDE_LINK if wide else _ROUND_LINK
    impulses = np.zeros(n)
    for start, source, rms in hits:
        if source != wire:
            impulses[start] += rms * 10 ** (links[source][wire] / 20.0)
    return impulses
