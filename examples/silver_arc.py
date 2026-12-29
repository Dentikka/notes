"""Silver Arc. Two short steps answer a wide portamento on one bow."""
import os

from notes import Note, Room, Song, Track, Violin, cat, place

# A star marks a slide into the note. Durations are eighth notes.
LINES = [
    (.52, "64/3 69/3* 67/1 65/1"),
    (.58, "64/2 62/1 60/1 59/3"),
    (.62, "60/2 64/2 69/3*"),
    (.51, "67/1 65/1 64/2 62/3"),
    (.67, "65/2 69/1 72/1 74/3"),
    (.74, "76/3 81/3* 79/1 77/1"),
    (.65, "76/2 72/2 69/1 67/1 65/1"),
    (.49, "64/3 59/3*"),
    (.53, "64/3 69/3* 67/1 65/1"),
    (.43, "64/2 62/1 64/1 69/4"),
]


def build(local, shift=0.):
    events = []
    for i, (strength, phrase) in enumerate(LINES):
        notes = []
        for word in phrase.split():
            pitch, width = map(int, word.rstrip("*").split("/"))
            note = Note(pitch, width/2, strength*(.87 if width == 1 else 1.))
            if local and notes:
                if word.endswith("*"):
                    note = note.finger_change(transition=.44, dip_db=4.5, dip_time=.38)
                else:
                    note = note.finger_change(transition=.012, dip_db=3.5, dip_time=.115)
            notes.append(note)
        arc = cat(notes).slur(f"arc-{i}", transition=.045, dip_db=2., dip_time=.115)
        events.append((i*4, arc.bow_dynamics([(0., -1.2), (.42, 1.4), (.72, .6), (1., -2.6)])))
    violin = Violin.concert(bow_texture=.83, soft_entry=1., bow_capture=1., vibrato_wander=1.,
                            bow_fluctuation=.75, vibrato=.112, vibrato_rate=5.38, shift_vibrato=shift)
    track = Track("violin", violin, fx=(Room(decay=1.48, size=.52, damp=.55, mix=.135),))
    return Song(track(place(events, length=40)), title="Silver Arc", key="A minor", sample_rate=44100,
                seed=106, bpm=82, tempo=[(0, 82), (8, 86), (16, 94), (24, 87), (28, 79), (36, 67)], loudness=-22.)


song = build(os.getenv("NOTES_LOCAL_SHIFT", "1") == "1", float(os.getenv("NOTES_SHIFT_VIBRATO", "0")))
