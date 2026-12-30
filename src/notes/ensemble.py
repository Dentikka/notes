"""A seven-part studio lineup with optional measured parameter tables."""
from dataclasses import replace

from notes.engine import (
    BassGuitar,
    Cabinet,
    Cello,
    Fader,
    Filter,
    Piano,
    RockKit,
    Room,
    SingleCoilGuitar,
    SteelGuitar,
    TwoStageDrive,
    Violin,
    build_instrument,
)
from notes.lang.song import Track


def studio_ensemble(*, piano=None, violin=(), cello=(), electric=(), acoustic=(), bass=(), pedal=(),
                    string_motion=0., cello_tuning=(), electric_treble=(), drive=None, electric_fader=(),
                    electric_pickup="bridge", controls=None, profile="studio"):
    """Return fresh playable Track objects with relative levels, pan and effects.

    Optional inputs are numeric calibration outputs. Pass a graded grand
    instrument spec for piano, a bow_response table for violin, string
    response tables for cello, pick_envelopes for electric, and tuples of
    open_stiffness coefficients for acoustic and bass. No files are read.
    The compiled score includes all settings and can be replayed on its own.

    string_motion enables slow finger and bow excursions. cello_tuning
    provides open-string cent offsets. electric_treble adjusts upper modes.
    drive holds rodent factory arguments. electric_fader points apply after
    the room, so moving a fader does not change the clipping threshold.
    electric_pickup selects bridge, neck or couple. controls maps track
    names to optional instrument fields, applied after the studio defaults.
    profile="chamber_rock" combines restrained bowed motion, legato fret
    contact and technique-specific bass releases with a softer grand and
    a studio snare. Explicit piano specs and drive settings take precedence.
    """
    if profile not in ("studio", "chamber_rock"):
        raise ValueError("profile must be studio or chamber_rock")
    chamber = profile == "chamber_rock"
    if piano is None:
        grand = Piano.grand(register_model="balanced", damper_model="graded", stretch_tuning=1.,
                            unison_motion=1., key_return=.86, restrike=1., repetition_damping=1.,
                            touch_voicing=1., fundamental_loss=(2.907323, -2.30848), stereo_width=.85,
                            ring_method="blocks")
        if chamber:
            grand = replace(grand, frame_softness=1., treble_catch=1.)
    else:
        grand = build_instrument(piano)
        if not isinstance(grand, Piano) or grand.damper_model != "graded":
            raise ValueError("piano must be a graded piano specification")
    grand = replace(grand, felt_return=1., pedal_contact=1.)
    bow = dict(vibrato_wander=1., bow_fluctuation=.8, finger_drift=string_motion, bow_swell=string_motion)
    high = Violin.concert(bow_response=violin, bow_texture=.83, bow_capture=1., soft_entry=1.,
                          vibrato=.13, vibrato_rate=5.47, **bow)
    low = Cello.arco(string_responses=cello, cello_string="auto", relative_strings=True, position_colour=1.,
                     register_balance=.66, vibrato=.105, vibrato_rate=5.1, open_tuning=cello_tuning,
                     open_vibrato=.15 if cello_tuning else 1., **bow)
    steel = SteelGuitar.concert(body_coupling=(0., 1., 1.), pick_edge=(1., .6), stereo_width=1.,
                                sympathetic=.35, open_stiffness=acoustic)
    if electric_pickup not in ("bridge", "neck", "couple"):
        raise ValueError("electric_pickup must be bridge, neck or couple")
    bridge = electric_pickup == "bridge"
    lead = SingleCoilGuitar.dual_pick(
        amplified=False, bridge_only=bridge, neck_only=electric_pickup == "neck",
        bridge_profile="warm" if bridge else "standard", bridge_attack=float(bridge and not (electric and electric[0])),
        pick_envelopes=electric, length_loss=1., wire_dispersion=1., wound_loss=1., pick_softness=1., pick_focus=1.,
        linked_stops=True, fret_response=1., fret_excitation=float(bridge), pull_off_level=.6, pick_return=.31,
        pick_treble=electric_treble,
    )
    settings = {"input_db": -35., "filter_position": .73}
    if chamber:
        settings["dynamics"] = .65
        lead = replace(lead, fret_contact=1., b_string_loss=1., sustain=1.2)
        steel = replace(steel, upper_beating=1., upper_touch=.75)
        high = Violin.chamber(bow_response=violin, quiet_finger=.85, bow_release=1.,
                              shift_vibrato=.8, finger_drift=string_motion)
        low = Cello.sostenuto(string_responses=cello, open_tuning=cello_tuning,
                              finger_drift=string_motion, bow_release=1., bow_build=0., bow_fluctuation=.8)
    if drive is not None:
        settings.update(drive)
    amp = (TwoStageDrive.rodent(**settings),
           Cabinet(model="stack_ribbon", room=0., tone=.16), Filter(cutoff=3850.),
           Filter(kind="peak", cutoff=2300., gain_db=-7.5, q=.92), Room(decay=.72, mix=.066))
    if electric_fader:
        amp += (Fader(points=electric_fader),)
    bottom = BassGuitar.studio(strike_model="travel", open_stiffness=bass, palm_response=1., palm_attack=1.)
    kit = RockKit.acoustic(kick_rebound=.5, floor_contact=1., shell_overheads=.45, shell_ambience=.15, snare_settle=1.)
    if chamber:
        bottom = replace(bottom, stop_response=1.)
        kit = replace(kit, stick_pulse=1., snare_low_mode=1., wire_bloom=1.)
    room = Room(decay=1.27, size=.56, damp=.56, mix=.11)
    tracks = {
        "piano": Track("piano", grand, gain=14., pan=-.09, sustain_pedal=pedal),
        "violin": Track("violin", high, gain=-7., pan=.21, fx=(room,)),
        "cello": Track("cello", low, gain=-9., pan=-.18, fx=(room,)),
        "acoustic": Track("acoustic", steel, gain=-4., pan=-.34),
        "electric": Track("electric", lead, gain=10.5, pan=.11, fx=amp),
        "bass": Track("bass", bottom, gain=-4.),
        "drums": Track("drums", kit, gain=-1.8),
    }
    if controls is not None:
        for name, changes in controls.items():
            if name not in tracks:
                raise ValueError(f"unknown ensemble track {name}")
            track = tracks[name]
            if chamber and name == "drums" and changes.get("snare_model", "studio") != "studio":
                changes = {"wire_bloom": 0., "snare_low_mode": 0., **changes}
            tracks[name] = replace(track, instrument=replace(track.instrument, **changes))
    return tracks
