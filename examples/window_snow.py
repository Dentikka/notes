"""Window Snow. A returning upper voice over three-note piano voicings."""
import json
import os
from dataclasses import replace
from fractions import Fraction as Q
from pathlib import Path

from notes import Note, Piano, Song, Track, place
from notes.engine import build_instrument

# Bass, inner voices and melody (durations in eighths).
BARS = [
    (39, 55, 62, .53, "70/3 67/1 65/2"),
    (38, 53, 58, .48, "65/2 62/1 63/1 65/2"),
    (36, 55, 63, .57, "67/3 70/1 72/2"),
    (32, 51, 60, .46, "70/1 68/3 67/1"),
    (41, 56, 63, .54, "68/2 72/2 75/2"),
    (43, 58, 65, .61, "74/3 70/1 67/2"),
    (44, 60, 67, .69, "75/2 79/2 77/1 75/1"),
    (46, 62, 68, .59, "74/4 72/1"),
    (39, 55, 62, .52, "70/3 67/1 65/2"),
    (36, 51, 58, .45, "63/2 67/2 70/2"),
    (32, 56, 60, .40, "68/3 67/1 65/2"),
    (39, 55, 58, .34, "63/6"),
]


def build(profile, pair=None):
    notes, pedal = [], []
    for bar, (bass, low, high, power, line) in enumerate(BARS):
        start = 3*bar
        pedal.extend([(start+.06, .82), (start+2.86, 0.)])
        for pitch, gain, delay in [(bass, .78, 0), (low, .57, .013), (high, .64, .022)]:
            notes.append((start+delay, Note(pitch, 2.45 if bar == 11 else 1.33, power*gain)))
        if bar < 11:
            notes.append((start+1.5, Note(bass+12, .91, power*.61)))
        pos = Q(0)
        for word in line.split():
            pitch, width = map(int, word.split("/"))
            dur = Q(width, 2)
            offset = .026 if not pos else .007
            accent = 1.08 if not pos else .85 if width == 1 else .98
            notes.append((start+pos+offset, Note(pitch, float(dur)-.055, power*accent)))
            pos += dur
    piano = Piano.grand(register_model="balanced", damper_model="graded", stretch_tuning=1., unison_motion=1.,
                        key_return=.86, restrike=1., repetition_damping=1., touch_voicing=1.,
                        fundamental_loss=(2.907323, -2.30848), stereo_width=.85, ring_method="blocks")
    if profile:
        piano = build_instrument(json.loads(Path(profile).read_text(encoding="utf-8")))
    if pair:
        rows = json.loads(Path(pair).read_text(encoding="utf-8"))
        piano = replace(piano, pair_profile=rows, stereo_width=1.)
    track = Track("grand", piano, sustain_pedal=pedal)
    return Song(track(place(notes, length=36)), title="Window Snow", key="Eb major", meter="3/4", bpm=74,
                tempo=[(0, 74), (6, 78), (12, 81), (18, 83), (21, 69), (24, 74), (30, 66), (33, 54)],
                seed=414, sample_rate=44100, loudness=-22.)


song = build(os.getenv("NOTES_GRAND_BALANCE"), os.getenv("NOTES_GRAND_PAIR"))
