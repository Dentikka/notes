"""An electric palm study and an A/B on Fault Line, with no external audio.

NOTES_PALM=band plays the new trio. riff and old_riff isolate the opening
eight bars with identical time, pitch, velocity, drive and master target.
study and old_study play the same eight muted DI notes with no amp or room.
"""
from __future__ import annotations

import os
import runpy
from dataclasses import replace
from pathlib import Path

from notes import Note, SingleCoilGuitar, Song, Track, place, stack
from notes.engine.coil import OPEN
from notes.lang.perform import perform


def dry(contact):
    events = []
    # Revisit the same pitch on different strings and contrast shorter speaking lengths.
    for j,(string,fret) in enumerate(((6,4),(6,9),(5,4),(5,12),(4,7),(3,2),(2,5),(1,7))):
        note = Note(OPEN[string-1]+fret,1.35,.75).param(string=string,palm_mute=True)
        events.append((j*1.5,note))
    instrument = SingleCoilGuitar.flatwound(amplified=False,palm_model='contact' if contact else 'waveguide')
    return Song(Track('electric',instrument)(place(events,length=12)),title='Heel of the hand',
                bpm=80,seed=31,sample_rate=44100,loudness=-24.)


def fault_line(mode):
    base = runpy.run_path(str(Path(__file__).with_name('fault_line.py')))['song']
    perf = perform(base.music)
    parts = []
    end = base.music.dur if mode=='band' else 28
    for name,track in perf.tracks.items():
        if mode!='band' and name!='electric':
            continue
        contact = name=='electric' and mode!='old_riff'
        if contact:
            track = replace(track,instrument=replace(track.instrument,palm_model='contact'))
        events = []
        for note in perf.events:
            if note.track!=name or note.time>=end:
                continue
            params = note.params.copy()
            if contact and params.get('palm_mute'):
                # Let the hand and the fret set the decay. Leave timing and
                # velocity unchanged, with the same two picked accents.
                params.pop('mute_decay')
                params.pop('mute_rise')
            tone=Note(note.pitch,note.dur,note.vel).param(**params)
            events.append((note.time,tone))
        parts.append(track(place(events,length=end)))
    return Song(stack(parts),title='Fault Line' if mode=='band' else 'Fault Line / guitar',
                meter=base.meter,key=base.key,tempo=[p for p in base.tempo if p[0]<end],
                sample_rate=base.sample_rate,seed=base.seed,loudness=base.loudness)


def build(mode):
    if mode in ('study','old_study'):
        return dry(mode=='study')
    if mode in ('band','riff','old_riff'):
        return fault_line(mode)
    raise ValueError('Unknown NOTES_PALM mode')


song=build(os.environ.get('NOTES_PALM','band'))
