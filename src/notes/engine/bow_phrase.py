"""Compile adjacent score events into one continuous bowed voice for DSP only."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from notes.ir.score import NoteEvent, TempoMap


def bow_phrases(events: Sequence[NoteEvent], tempo: TempoMap) -> list[NoteEvent]:
    """Keep independent voices separate, break at rests and reject ambiguous overlaps."""
    groups: dict[str, list[int]] = {}
    for i, e in enumerate(events):
        group = e.param('bow_group')
        if group is not None:
            if not isinstance(group, str) or not group:
                raise ValueError('bow_group must be a nonempty string')
            groups.setdefault(group, []).append(i)
    result: dict[int, NoteEvent] = dict(enumerate(events))
    for indices in groups.values():
        indices.sort(key=lambda i: events[i].time)
        first = indices[0]
        points = []
        for pos, j in enumerate(indices[1:], start=1):
            i = indices[pos-1]
            prev, note = events[i], events[j]
            if prev.end > note.time:
                raise ValueError('overlapping notes on one bow, use separate bow groups')
            if prev.end < note.time:
                first, points = j, []
                continue
            start = events[first]
            params = dict(start.params)
            if dict(note.params) != params:
                raise ValueError('continuous bow requires common note parameters, use velocity for dynamics')
            if any(name in params for name in ('pitch_points', 'bend', 'slide', 'bow_points')):
                raise ValueError('continuous bow already defines its own pitch path')
            width = params.get('bow_transition', .045)
            if isinstance(width, bool) or not isinstance(width, (float, int)) or not 0 < width <= .25:
                raise ValueError('bow_transition must be in (0, .25] seconds')
            boundary = tempo.seconds(note.time)
            half = min(width/2, .4*(boundary-tempo.seconds(prev.time)), .4*(tempo.seconds(note.end)-boundary))
            local = boundary-tempo.seconds(start.time)
            points.extend(((local-half, prev.pitch-start.pitch, prev.vel),
                           (local+half, note.pitch-start.pitch, note.vel)))
            del result[j]
            # Only materialize the complete path once per connected phrase.
            if pos+1 == len(indices) or events[indices[pos+1]].time != note.end:
                params['bow_points'] = tuple(points)
                result[first] = replace(start, dur=note.end-start.time, params=tuple(sorted(params.items())))
    return list(result.values())


def bow_curves(points, t):
    """Smooth pitch offsets and touch at the same boundaries, with flat endpoints."""
    path = np.asarray(points, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 3 or len(path) < 2 or not np.isfinite(path).all()
            or path[0, 0] < 0 or np.any(np.diff(path[:, 0]) <= 0)
            or np.any((path[:, 2] < 0) | (path[:, 2] > 1))):
        raise ValueError('bow_points require increasing seconds, semitone offset and velocity in [0,1]')
    i = np.clip(np.searchsorted(path[:, 0], t), 1, len(path)-1)
    u = np.clip((t-path[i-1, 0])/(path[i, 0]-path[i-1, 0]), 0., 1.)
    w = u*u*(3.-2.*u)
    return tuple((1.-w)*path[i-1, col]+w*path[i, col] for col in (1, 2))
