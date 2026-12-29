from fractions import Fraction

import pytest
from notes import Note, SingleCoilGuitar, Song, Track, place
from notes.engine import RenderContext
from notes.engine.mixer import _choke_cuts
from notes.engine.steel_link import links
from notes.lang.guitar import guitar_legato


def score(keys, lengths=None):
    line = place([(i/2, Note(key, .45 if lengths is None else lengths[i])) for i, key in enumerate(keys)])
    return Song(Track("lead", SingleCoilGuitar.dual_pick(linked_stops=True))(line),
                bpm=90, tempo=[(0, 90), (1, 120)]).compile()


def test_linked_path_reaches_the_engine():
    s = score([74, 76, 78, 81, 78, 76, 74])
    line = guitar_legato(s.events, s.tempo_map())
    assert [(e.time, e.pitch, e.vel) for e in line] == [(e.time, e.pitch, e.vel) for e in s.events]
    assert all(a.end == b.time for a, b in zip(line[:-1], line[1:], strict=True))
    assert line[-1].end == s.events[-1].end
    g = SingleCoilGuitar.dual_pick(linked_stops=True)
    cuts = _choke_cuts(g.choke_groups(), line, group_for=lambda e: g.choke_group_for(e.pitch, dict(e.params)))
    incoming, _ = links(line, s.tempo_map(), RenderContext(44100, 90), cuts, electric=True)
    assert len(incoming) >= 4
    assert set(incoming) == {i for i, e in enumerate(line) if e.param("legato")}


def test_phrase_boundaries_and_string_choices():
    from dataclasses import replace

    s = score([67, 69, 69, 70, 72, 74], [.45, .45, .45, .45, .1, .4])
    line = list(s.events)
    line[0] = replace(line[0], params=(("string", 2),))
    line[2] = replace(line[2], params=(("hold", False),))
    line[4] = replace(line[4], params=(("pick_again", True),))
    result = guitar_legato(line, s.tempo_map(), gap=.15)
    assert result[0].param("string") == 2
    assert not any(result[i].param("legato") for i in [0, 2, 3, 4, 5])
    assert result[2].dur == line[2].dur
    assert result[4].dur == line[4].dur
    assert guitar_legato([], s.tempo_map()) == ()
    with pytest.raises(ValueError):
        guitar_legato([replace(line[0], dur=Fraction(1)), *line[1:]], s.tempo_map())
    with pytest.raises(ValueError):
        guitar_legato([replace(line[0], pitch=90)], s.tempo_map())
