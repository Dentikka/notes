"""Open Air. The same A moves from a stopped D string to the open A."""
import os

from notes import Note, Room, Song, Track, Violin, cat, place

# Written string, MIDI pitch and duration in eighth notes.
BOWS = (
    (.58, "D69/3 A69/3 A72/2"),
    (.52, "A71/2 A69/2 D67/3"),
    (.60, "D65/3 D62/3 D64/2"),
    (.46, "D67/1 D65/1 D64/3 G60/2"),
    (.66, "D69/2 A69/2 A72/2 A74/2"),
    (.72, "A76/3 E76/2 E77/1 E76/1"),
    (.61, "A74/3 A72/1 A71/2 D67/1"),
    (.42, "D69/3 A69/5"),
)


def build(depth):
    events = []
    for i, (power, words) in enumerate(BOWS):
        notes = []
        for word in words.split():
            key, width = map(int, word[1:].split("/"))
            notes.append(Note(key, width/2, power*(.87 if width == 1 else 1.)).param(violin_string=word[0]))
        arc = cat(notes).slur(f"air-{i}", transition=.036, dip_db=2.2, dip_time=.11)
        events.append((4*i, arc.bow_dynamics([(0., -1.2), (.33, 1.1), (.68, .45), (1., -2.6)])))
    violin = Violin.concert(bow_texture=.83, soft_entry=1., bow_capture=1., vibrato_wander=1.,
                            bow_fluctuation=.75, vibrato=.135, vibrato_rate=5.4, shift_vibrato=1., open_vibrato=depth)
    track = Track("violin", violin, fx=(Room(decay=1.35, size=.52, damp=.6, mix=.11),))
    return Song(track(place(events, length=32)), title="Open Air", key="A minor", sample_rate=44100,
                seed=182, bpm=72, tempo=[(0, 72), (8, 77), (16, 84), (24, 76), (28, 62)], loudness=-22.)


song = build(float(os.getenv("NOTES_OPEN_VIBRATO", ".15")))
