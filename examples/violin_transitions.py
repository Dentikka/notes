"""Compare hand-labelled TU-Note two-note exercises with generated transitions.

The demo is an independent melody. Only measured features are saved by the audit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from notes import Note, Rest, Song, Track, Violin, cat, parse_pitch
from notes.ears import load
from notes.ears.bow_transition import bow_transition
from notes.engine import render_score

SR = 24000
STYLES = {
    'slur': dict(transition=.045),
    'fast': dict(transition=.010),
    'finger': dict(transition=.010, dip_db=5.5, dip_time=.14),
    'glide': dict(transition=.400),
}


def demo(style):
    phrases = [
        [(64, .75, .53), (69, 1.25, .66), (67, .5, .61), (64, .5, .47)],
        [(62, .75, .5), (67, 1.25, .62), (65, .5, .53), (64, .25, .42)],
        [(60, .5, .51), (65, .5, .58), (69, 1., .73), (72, 1., .79)],
        [(71, 1., .69), (67, .5, .6), (64, 1.25, .48)],
        [(62, .5, .53), (64, .5, .58), (65, .5, .63), (72, 1.5, .77)],
        [(71, 1., .7), (69, .5, .62), (64, 1.25, .5)],
        [(65, 1., .59), (64, .5, .5), (62, .5, .45), (59, 1., .43)],
        [(60, 2.85, .45)],
    ]
    bars = []
    for i, notes in enumerate(phrases):
        phrase = cat(*(Note(p, length, velocity) for p, length, velocity in notes))
        bars.append(phrase.slur(f'stroke-{i}', **STYLES[style]))
        if phrase.dur < 3:
            bars.append(Rest(3-phrase.dur))
    return Song(Track('violin', Violin(bow_noise_lowpass=4200.))(cat(*bars)),
                tempo=[(0, 98), (12, 104), (18, 93), (21, 76)], meter='3/4',
                title='Sparrow flight', seed=271, loudness=-22)


def describe(r):
    return dict(width_ms=r.width*1000, dip_db=r.dip_db, periodicity=r.minimum_periodicity,
                first=r.first_pitch, second=r.second_pitch, center=r.center)


def audit(cases, output):
    rows = []
    for case in cases:
        for key in ('audio', 'labels'):
            if hashlib.sha256(Path(case[key]).read_bytes()).hexdigest() != case[key+'_sha256']:
                raise ValueError(f'wrong {key} hash')
        marks = [line.split() for line in Path(case['labels']).read_text().splitlines() if line.strip()]
        steady = [i for i, (_, state) in enumerate(marks) if state == '1']
        if len(steady) != 2 or steady[1] != steady[0]+2 or marks[steady[0]+1][1] != '2':
            raise ValueError(f"expected a single annotated transition in {case['id']}")
        start, end = [float(marks[i][0]) for i in (steady[0]+1, steady[1])]
        first, second = parse_pitch(case['first']), parse_pitch(case['second'])
        audio = load(case['audio'], sr=SR).mean(0)
        row = dict(id=case['id'], articulation=case['articulation'], strings=case['strings'],
                   dynamic=case['dynamic'], direction=case['direction'], interval=case['interval'],
                   labelled_ms=(end-start)*1000)
        rows.append(row)
        try:
            ref = bow_transition(audio, SR, first, second, start=start, end=end, tuning=443.)
        except ValueError as exc:
            row['rejected'] = str(exc)
            print(case['id'], exc, flush=True)
            continue
        row['reference'] = describe(ref)
        vel = .55 if case['dynamic'] == 'mp' else .9
        for name, options in STYLES.items():
            pair = (Note(first, .6, vel)+Note(second, .6, vel)).slur(**options)
            song = Song(Track('test', Violin(vibrato=0.))(pair), bpm=60, sample_rate=SR,
                        a4=443., loudness=None, seed=271)
            signal = render_score(song.compile()).audio[0]
            start_s, end_s = (.35, .85) if case['articulation'] == 'glissando' else (.45, .75)
            row[name] = describe(bow_transition(signal, SR, first, second,
                                                start=start_s, end=end_s, tuning=443.))
        print(case['id'], round(ref.width*1000), round(ref.dip_db, 2), flush=True)
    output.write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')


if __name__ == '__notes__':
    song = demo(os.environ.get('NOTES_VIOLIN_TRANSITION', 'slur'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    audit(json.loads(args.manifest.read_text()), args.output)
