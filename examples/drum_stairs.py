"""Ten strikes. Two accents each on the kick and four toms, without spatial effects."""
import os

from notes import Note, RockKit, Song, Track, place
from notes.ir import GM_DRUMS


def build(mode="studio"):
    kit = RockKit(shell_model=mode)
    parts = []
    for j, name in enumerate(("kick", "tom_hi", "tom_mid", "tom_lo", "tom_floor")):
        for i, velocity in enumerate((.32, .91)):
            note = Note(GM_DRUMS[name], .18, velocity).param(sound=name)
            parts.append((4*j + 2*i, note))
    return Song(Track("kit", kit)(place(parts, length=20)), title="Ten strikes", bpm=84,
                seed=7612, sample_rate=44100, loudness=-25.)


song = build(os.environ.get("NOTES_STRIKES","studio"))
