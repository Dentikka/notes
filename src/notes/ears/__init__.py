"""Ears: how a render sounds to a model (CLAP, needs ``pip install 'notes[ears]'``), and how it
measures up against a reference recording (`compare`, numpy and scipy only)."""

from notes.ears.aesthetics import AestheticsEar, fetch_aesthetics
from notes.ears.bow_contour import fit_bow_contour, fit_bow_treble
from notes.ears.bow_entry import bow_engagement, fit_violin_attack_times, fit_violin_entry
from notes.ears.bow_match import BowMatch, fit_bow_voice, fit_violin_air
from notes.ears.bow_phase import bow_phase_motion, fit_bow_phase
from notes.ears.bow_reversal import BowReversal, bow_reversal
from notes.ears.bow_separation import bow_pause
from notes.ears.bow_texture import BowTexture, measure_bow_texture
from notes.ears.cello_body import CelloBodyMatch, CelloReference, compare_cello_bodies
from notes.ears.chord_balance import ChordBalance, chord_balance
from notes.ears.chord_colour import fit_flatwound_bloom
from notes.ears.clap import CLAP_SAMPLE_RATE, DEFAULT_MODEL, Ear, Tag, cosine, format_report, to_clap_rate, windows
from notes.ears.compare import ANALYSIS_RATE, Comparison, compare, format_comparison, listening, load
from notes.ears.drive_response import DriveResponse, drive_response
from notes.ears.excitation_fit import ExcitationBasis, ExcitationGainFit, excitation_basis, fit_excitation_gains
from notes.ears.fit import FitResult, fit_loss, fit_reference
from notes.ears.grand_balance import (
    GrandChord,
    KeyBalance,
    fit_grand_balance,
    fit_grand_chords,
    fit_grand_pair,
    grand_chord,
    key_balance,
)
from notes.ears.grand_colour import fit_grand_colour, grand_bands, voice_grand_colour
from notes.ears.grand_decay import GrandDecayFit, GrandStrike, fit_grand_decay, fit_ring_balance
from notes.ears.idmt import idmt_music
from notes.ears.inharmonicity import (
    InharmonicPartial,
    PartialPitchFit,
    StringInharmonicity,
    fit_partial_pitch_cents,
    string_inharmonicity,
)
from notes.ears.keyboard_energy import KeyboardEnergy, keyboard_energy
from notes.ears.mert import MertEar
from notes.ears.modal_pluck_fit import ModalPluckGeometryFit, ModalPluckObservation, ModalPluckTrial, fit_modal_pluck
from notes.ears.note_onset import OnsetCheck, check_note_onset, key_onset, pluck_onset
from notes.ears.note_profile import PartialDecay, harmonic_shape_distance, infer_expression_points, partial_decays
from notes.ears.nylon_touch import NylonTouch, nylon_touch
from notes.ears.partial_envelopes import PartialEnvelopes, PartialGainFit, fit_partial_gains, partial_envelopes
from notes.ears.percussion import BandPeakTrajectory, band_peak_trajectory, compare_peak_trajectories
from notes.ears.pick_gesture import PickGesture, pick_gesture
from notes.ears.pick_timing import PalmStop, PickTime, palm_stop, pick_onsets
from notes.ears.polyphonic import TemplateTrack, notes_from_templates, template_track
from notes.ears.shared_lines import LineShare, SharedLines, find_shared_lines
from notes.ears.spectral import spectral_profile
from notes.ears.steel_motion import PluckMotion, pluck_motion
from notes.ears.strum_balance import StrumBalance, fit_strum_balance
from notes.ears.texture import (
    InterharmonicEnergy,
    RoughnessEstimate,
    TextureFitResult,
    estimate_roughness,
    fit_roughness,
    interharmonic_energy,
)
from notes.ears.timbre import TimbreError, TimbreProbe, TimbreRanking, rank_instruments, timbre_onset
from notes.ears.timbre_diagnostics import (
    TimbreChange,
    TimbreDiagnosis,
    TimbreSeparation,
    diagnose_timbre,
    paired_timbre_change,
    paired_timbre_test,
    timbre_contrast,
    timbre_signature,
)
from notes.ears.transcribe import tracked_music
from notes.ears.tuning import KnownNoteTuning, fit_open_tuning, known_note_tuning
from notes.ears.vibrato import (
    BowBodySelection,
    bow_spread,
    fit_bow_balance,
    fit_bow_body,
    fit_bow_response,
    fit_bow_rolloff,
    fit_bow_variation,
    fit_bowed_note,
    fit_finger_hand,
    fit_finger_pulses,
    fit_finger_style,
    fit_violin_strings,
    select_bow_body,
)
from notes.ears.vocab import TEMPLATES, VOCABULARY

__all__ = [
    "KeyBalance",
    "GrandChord",
    "grand_chord",
    "fit_grand_chords",
    "key_balance",
    "fit_grand_balance",
    "fit_grand_pair",
    "fit_bow_response",
    "fit_violin_strings",
    "fit_bow_variation",
    "fit_bow_balance",
    "fit_bow_body",
    "fit_bow_rolloff",
    "BowBodySelection",
    "select_bow_body",
    "fit_finger_pulses",
    "fit_finger_hand",
    "fit_finger_style",
    "bow_spread",
    "fit_bowed_note",
    "GrandDecayFit",
    "GrandStrike",
    "fit_grand_decay",
    "fit_grand_colour",
    "grand_bands",
    "voice_grand_colour",
    "fit_ring_balance",
    "TimbreError",
    "TimbreProbe",
    "TimbreRanking",
    "rank_instruments",
    "TimbreDiagnosis",
    "TimbreChange",
    "paired_timbre_change",
    "TimbreSeparation",
    "paired_timbre_test",
    "diagnose_timbre",
    "timbre_signature",
    "timbre_contrast",
    "timbre_onset",
    "CelloBodyMatch",
    "CelloReference",
    "compare_cello_bodies",
    "ANALYSIS_RATE",
    "CLAP_SAMPLE_RATE",
    "DEFAULT_MODEL",
    "TEMPLATES",
    "VOCABULARY",
    "Comparison",
    "NylonTouch",
    "nylon_touch",
    "DriveResponse",
    "drive_response",
    "ChordBalance",
    "PickGesture",
    "PluckMotion",
    "PalmStop",
    "PickTime",
    "palm_stop",
    "pick_onsets",
    "pick_gesture",
    "pluck_motion",
    "BandPeakTrajectory",
    "AestheticsEar",
    "Ear",
    "ExcitationBasis",
    "ExcitationGainFit",
    "FitResult",
    "InharmonicPartial",
    "InterharmonicEnergy",
    "KeyboardEnergy",
    "KnownNoteTuning",
    "fit_open_tuning",
    "LineShare",
    "MertEar",
    "ModalPluckGeometryFit",
    "ModalPluckObservation",
    "ModalPluckTrial",
    "OnsetCheck",
    "PartialDecay",
    "PartialEnvelopes",
    "PartialGainFit",
    "PartialPitchFit",
    "RoughnessEstimate",
    "SharedLines",
    "TextureFitResult",
    "StringInharmonicity",
    "Tag",
    "TemplateTrack",
    "compare",
    "chord_balance",
    "fit_bow_contour",
    "BowMatch",
    "fit_bow_voice",
    "fit_bow_phase",
    "bow_phase_motion",
    "fit_violin_air",
    "fit_violin_entry",
    "bow_engagement",
    "fit_violin_attack_times",
    "fit_bow_treble",
    "fit_flatwound_bloom",
    "fit_strum_balance",
    "StrumBalance",
    "band_peak_trajectory",
    "bow_pause",
    "BowReversal",
    "bow_reversal",
    "BowTexture",
    "measure_bow_texture",
    "compare_peak_trajectories",
    "check_note_onset",
    "key_onset",
    "pluck_onset",
    "cosine",
    "fit_loss",
    "excitation_basis",
    "fit_excitation_gains",
    "fit_modal_pluck",
    "fit_partial_gains",
    "fit_partial_pitch_cents",
    "fetch_aesthetics",
    "fit_reference",
    "fit_roughness",
    "estimate_roughness",
    "format_comparison",
    "format_report",
    "listening",
    "infer_expression_points",
    "harmonic_shape_distance",
    "idmt_music",
    "keyboard_energy",
    "known_note_tuning",
    "interharmonic_energy",
    "load",
    "notes_from_templates",
    "partial_decays",
    "partial_envelopes",
    "find_shared_lines",
    "string_inharmonicity",
    "spectral_profile",
    "template_track",
    "to_clap_rate",
    "tracked_music",
    "windows",
]
