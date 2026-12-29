"""Plan connected left-hand groups for a single guitar melody."""
from dataclasses import replace

from notes.engine.instruments.strings import _STANDARD_TUNING


def guitar_legato(events, tempo, *, gap=.25, reach=5, group_size=5):
    """Return a fingered monophonic line for a linked-stops guitar.

    Keep written onsets, pitches and explicit strings. Sustain through
    gaps of at most gap seconds, including across string changes. Re-pick
    repeated pitches, wide stretches, muted attacks and new phrases.
    Set pick_again=True on a note to force an accent. For an explicit
    rest set hold=False on the preceding note. Replaces legato flags.
    """
    if (type(gap) not in (int, float) or not 0 <= gap <= .5
            or type(reach) is not int or not 1 <= reach <= 7
            or type(group_size) is not int or not 1 <= group_size <= 12):
        raise ValueError("invalid guitar phrase limits")
    line = list(events)
    if not line:
        return ()
    tuning = _STANDARD_TUNING[::-1]
    choices, joins = [], []
    for i, note in enumerate(line):
        wire = note.param("string")
        if (note.track != line[0].track or not note.pitched or not note.vel or note.dur <= 0
                or (wire is not None and (type(wire) is not int or not 1 <= wire <= 6))):
            raise ValueError("expected one pitched guitar line with strings 1..6")
        options = {s: note.pitch-key for s, key in enumerate(tuning, 1)
                   if wire in (None, s) and 0 <= note.pitch-key <= 20}
        if not options:
            raise ValueError("unplayable guitar position")
        choices.append(options)
        if i:
            prev = line[i-1]
            if prev.end > note.time:
                raise ValueError("overlapping guitar notes")
            pause = tempo.seconds(note.time)-tempo.seconds(prev.end)
            sustain = (pause <= gap+1.e-10 and prev.param("hold", True) and
                       not any(e.param("palm_mute") or e.param("damp_strings") for e in (prev, note)))
            if sustain:
                line[i-1] = replace(prev, dur=note.time-prev.time)
            joins.append(sustain and note.pitch != prev.pitch and not note.param("pick_again"))
    # Minimize picks and position changes subject to the whole group's
    # hand span. Prefer a new pick after a long hold, not mid-run.
    paths = [{0: (0., ())}]
    for end in range(1, len(line)+1):
        best = {}
        for wire in choices[end-1]:
            frets = []
            for start in range(end-1, max(-1, end-group_size-1), -1):
                if wire not in choices[start] or (start < end-1 and not joins[start]):
                    break
                frets.append(choices[start][wire])
                if max(frets)-min(frets) > reach:
                    break
                cost = 1.+.008*sum(abs(f-9) for f in frets)
                if start and joins[start-1]:
                    duration = tempo.seconds(line[start].time)-tempo.seconds(line[start-1].time)
                    cost += max(0., .45-duration)
                for last, (prior, path) in paths[start].items():
                    shift = 0. if not last else .035*abs(last-wire)
                    total = prior+cost+shift
                    if wire not in best or total < best[wire][0]:
                        best[wire] = total, path+((start, end, wire),)
        paths.append(best)
    for start, end, wire in min(paths[-1].values())[1]:
        for i in range(start, end):
            params = dict(line[i].params, string=wire, legato=i != start)
            for key in ("hold", "pick_again"):
                params.pop(key, None)
            line[i] = replace(line[i], params=tuple(sorted(params.items())))
    return tuple(line)
