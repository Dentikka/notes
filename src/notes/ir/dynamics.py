"""Shared validation for relative-time bow dynamics in the DSL and renderer."""
from __future__ import annotations

from numbers import Real


def bow_turn_controls(row) -> tuple[float, float, float, float]:
    """Braking time, recovery time (seconds), residual pressure level (dB)."""
    if (not isinstance(row, (tuple, list)) or len(row) != 4
            or any(isinstance(v, bool) or not isinstance(v, Real) for v in row)):
        raise ValueError('bow_turn requires numeric brake, recovery, residual_db and pause')
    brake, recovery, level, pause = row
    if not (.005 <= brake <= .6 and .005 <= recovery <= .6 and -40. <= level <= 0. and 0 <= pause <= 1.):
        raise ValueError('bow_turn needs ramps in [.005,.6] s, residual_db in [-40,0] and pause in [0,1] s')
    return float(brake), float(recovery), float(level), float(pause)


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
