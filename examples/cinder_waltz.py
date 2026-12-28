"""Cinder Waltz. A single rising question passed between three lead voices."""

from fractions import Fraction as Q

from notes import (
    BassGuitar,
    Cabinet,
    Cello,
    Delay,
    Filter,
    Note,
    Piano,
    RockKit,
    Room,
    SingleCoilGuitar,
    Song,
    SteelGuitar,
    Track,
    TwoStageDrive,
    Violin,
    cat,
    hit,
    place,
)

# Bass, two inner voices and a high thread for the piano.
HARMONY = {
    "Em": (40, 47, 55, 64),
    "C": (36, 48, 55, 64),
    "G": (31, 47, 55, 62),
    "B": (35, 47, 54, 63),
    "Am": (33, 48, 57, 64),
    "D": (38, 45, 54, 62),
}
CHART = ["Em", "C", "G", "B", "Em", "C", "Am", "B", "C", "D", "Em", "G", "Am", "C", "D", "B", "Em", "C", "B", "Em"]
END = 3 * len(CHART)
SPACE = Room(size=0.6, decay=1.13, damp=0.58, mix=0.13)
CALL = [(52, 3), (55, 1), (59, 2), (60, 3), (59, 1), (55, 2)]


def arc(start, notes, velocity, octave=0, end="lift"):
    voices = []
    pos = 0
    for pitch, width in notes:
        item = Note(pitch + octave, Q(width, 2), velocity * (0.81 if width == 1 else 1.0))
        if pos == 6:
            item = item.rebow(brake=0.063, recovery=0.084, residual_db=-13.0)
        voices.append(item)
        pos += width
    line = cat(voices).slur(f"theme-{start}", transition=0.025, dip_time=0.061, dip_db=2.4)
    line = line.bow_dynamics([(0.0, -1.6), (0.4, 1.3), (0.72, 0.5), (1.0, -2.7)])
    if not octave:
        line = line.param(bow_end=end)
    return 3 * start, line


def strings():
    low = [
        arc(0, CALL, 0.54),
        arc(2, [(50, 2), (55, 3), (54, 1), (51, 3), (47, 2)], 0.49, end="stop"),
        arc(16, CALL, 0.51),
        arc(18, [(54, 2), (51, 3), (47, 1), (40, 5)], 0.44, end="ring"),
    ]
    high = [
        arc(4, CALL, 0.63, 12),
        arc(6, [(57, 1), (60, 2), (64, 3), (63, 3), (59, 2)], 0.62, 12),
        arc(8, [(64, 4), (67, 2), (66, 2), (64, 1), (62, 2)], 0.69, 12),
        arc(14, [(62, 2), (64, 1), (66, 3), (63, 4)], 0.54, 12),
    ]
    cell = Cello.stopped(
        relative_strings=True,
        cello_string="auto",
        position_colour=1.0,
        register_balance=0.66,
        bow_onset=1.0,
        release=0.18,
        vibrato=0.09,
        pressure=0.49,
        bow_noise=0.016,
        bow_noise_lowpass=4200.0,
    )
    violin = Violin.concert(violin_color=1.0, vibrato=0.11, vibrato_rate=5.38, attack=0.059, release=0.28)
    return Track("cello", cell, gain=-10.0, pan=0.09, fx=(SPACE,))(place(low, length=END)) | Track(
        "violin", violin, gain=-6.0, pan=-0.16, fx=(SPACE,)
    )(place(high, length=END))


def keyboard():
    events = []
    pedal = []
    for i, c in enumerate(CHART):
        root, inner, middle, top = HARMONY[c]
        v = 0.47 if i < 4 else 0.41 if i >= 16 else 0.56
        if i == 19:
            for j, key in enumerate((root, inner, middle, top)):
                events.append((i * 3 + j * 0.046, Note(key, 2.7 - j * 0.05, 0.43 - 0.023 * j)))
        else:
            if i < 4 or i >= 16:
                events.append((i * 3, Note(root, 1.55, v)))
            for t, k in (
                [(0.51, inner), (1.02, middle), (1.5, top), (2.47, middle)]
                if i < 4 or i >= 16
                else [(1.0, inner), (1.018, middle), (2.0, top)]
            ):
                if i in (7, 15) and t >= 2.0:
                    continue
                events.append((i * 3 + t, Note(k, 0.49 if t > 2 else 0.72, v * (0.8 if k == top else 0.95))))
        pedal.extend([(i * 3 + 0.07, 0.72), (i * 3 + 2.86, 0.0)])
    return Track("piano", Piano.grand(), gain=13.0, pan=0.19, sustain_pedal=pedal, fx=(SPACE,))(
        place(events, length=END)
    )


GRIPS = {
    "Em": ((6, 40), (4, 52), (3, 55), (2, 59)),
    "C": ((5, 48), (4, 52), (3, 55), (2, 60)),
    "G": ((6, 43), (4, 50), (3, 55), (2, 59)),
    "B": ((5, 47), (4, 51), (3, 57), (2, 59)),
    "Am": ((5, 45), (4, 52), (3, 57), (2, 60)),
    "D": ((4, 50), (3, 57), (2, 62), (1, 66)),
}


def acoustic():
    events = []
    for i in [*range(4, 16), 17, 18]:
        for j, t in enumerate([0, 1.02, 1.5, 2.04]):
            if i in (7, 15, 18) and j == 3:
                continue
            wire, key = GRIPS[CHART[i]][j]
            power = (0.53, 0.39, 0.45, 0.43)[j] * (0.8 if i >= 16 else 1.0)
            events.append((3 * i + t, Note(key, min(1.63, 2.9 - t), power).param(string=wire)))
    return Track("steel", SteelGuitar(), gain=-5.0, pan=-0.38, fx=(SPACE,))(place(events, length=END))


def solo():
    plan = [
        (64, 3),
        (67, 1),
        (71, 2),
        (71, 3),
        (69, 1),
        (67, 2),
        (69, 2),
        (72, 1),
        (76, 3),
        (79, 2),
        (76, 1),
        (72, 2),
        (71, 1),
        (69, 4),
        (66, 2),
        (63, 3),
        (59, 1),
    ]
    events = []
    tick = 0
    for key, width in plan:
        wire = 1 if key >= 71 else 2 if key >= 64 else 3
        params = dict(string=wire, pick_hardness=0.44)
        if tick in (0, 15):
            params.update(slide=-2.0, slide_time=0.075)
        if width >= 3:
            params.update(vibrato=0.11, vibrato_delay=0.21, vibrato_rate=5.2)
        events.append(
            (30 + Q(tick, 2), Note(key, Q(width, 2) - Q(1, 48), 0.82 if tick % 6 == 0 else 0.7).param(**params))
        )
        tick += width
    source = SingleCoilGuitar.dual_pick(
        amplified=False, pick_softness=1.0, pick_focus=1.0, length_loss=1.0, wire_dispersion=1.0, wound_loss=1.0
    )
    fx = (
        TwoStageDrive.rodent(input_db=-35.0),
        Cabinet(model="stack_mic", tone=0.14, room=0.0),
        Filter(cutoff=3850.0),
        Filter(kind="peak", cutoff=2150.0, gain_db=-7.8, q=0.92),
        Delay(time=0.75, mix=0.069, feedback=0.18, tone=2200.0),
        SPACE,
    )
    return Track("electric", source, gain=4.0, pan=0.075, fx=fx)(place(events, length=END))


def rhythm():
    drums = []
    bass = []
    for i in range(4, 17):
        root = HARMONY[CHART[i]][0]
        bass.append((3 * i, Note(root, 1.79 if i < 16 else 2.45, 0.81)))
        if i not in (7, 15, 16):
            bass.append((3 * i + 2, Note(root + 7, 0.76, 0.64)))

        def strike(t, name, v, bar=i, **kw):
            drums.append((3 * bar + t, hit(name, 0.12, v).param(**kw)))

        strike(0, "kick", 0.86)
        if i in (4, 10, 16):
            strike(0, "crash", 0.58)
        if i == 16:
            continue
        strike(1, "snare", 0.75, rimshot=0.18, hit_position=0.17)
        if i in (7, 15):
            strike(1.75, "tom_hi", 0.64)
            strike(2, "tom_mid", 0.73)
            strike(2.5, "tom_floor", 0.81)
        elif i % 2:
            strike(2.5, "kick", 0.66)
        for t in (0, 0.5, 1, 1.5, 2, 2.5):
            if (i in (7, 15) and t >= 1.5) or (i in (4, 10) and t == 0):
                continue
            strike(t, "ride" if i >= 10 else "hat", 0.46 if t == 0 else 0.29 if t % 1 else 0.37)
    return Track("bass", BassGuitar.studio(), gain=-3.3)(place(bass, length=END)) | Track(
        "kit", RockKit.acoustic(), gain=-1.85
    )(place(drums, length=END))


song = Song(
    strings() | keyboard() | acoustic() | solo() | rhythm(),
    title="Cinder Waltz",
    meter="3/4",
    key="E minor",
    bpm=105,
    seed=822,
    tempo=[
        (0, 98),
        (6, 105),
        (11, 93),
        (12, 108),
        (24, 112),
        (30, 115),
        (42, 108),
        (47, 89),
        (48, 99),
        (54, 91),
        (57, 74),
    ],
    sample_rate=44100,
    loudness=-20.0,
)
