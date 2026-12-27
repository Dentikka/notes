"""Shared validation for relative-time bow dynamics in the DSL and renderer."""
from __future__ import annotations

from numbers import Real


def bow_dynamics_points(rows) -> tuple[tuple[float, float], ...]:
    if not isinstance(rows, (tuple, list)) or len(rows) > 32:
        raise ValueError('bow_dynamics requires up to 32 position, dB pairs')
    result = []
    for row in rows:
        if (not isinstance(row, (tuple, list)) or len(row) != 2
                or any(isinstance(v, bool) or not isinstance(v, Real) for v in row)):
            raise ValueError('bow_dynamics requires numeric position, dB pairs')
        time, level = row
        if (not 0 <= time <= 1 or not -36 <= level <= 12
                or (result and time <= result[-1][0])):
            raise ValueError('bow_dynamics needs increasing positions in [0,1] and levels in [-36,12] dB')
        result.append((float(time), float(level)))
    return tuple(result)
