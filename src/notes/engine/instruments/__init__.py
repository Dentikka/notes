"""Built-in instruments; importing this package registers them."""

from notes.engine.instruments.acoustic import AcousticGuitar, NylonGuitar
from notes.engine.instruments.classical import ClassicalGuitar
from notes.engine.instruments.coupled_piano import CoupledPiano
from notes.engine.instruments.drums import DrumKit
from notes.engine.instruments.fm import FM, Bell, EPiano
from notes.engine.instruments.modal_bowed import ModalBowedString
from notes.engine.instruments.modal_string import ModalString
from notes.engine.instruments.noise import Noise
from notes.engine.instruments.orchestral import BowedString, Cello, Piano, Violin
from notes.engine.instruments.rock_drums import RockKit
from notes.engine.instruments.single_coil import SingleCoilGuitar
from notes.engine.instruments.spectral import SpectralTone
from notes.engine.instruments.spectral_bank import SpectralBank
from notes.engine.instruments.steel import SteelGuitar
from notes.engine.instruments.strings import BassGuitar, ElectricGuitar, Pluck
from notes.engine.instruments.synth import Bass, Lead, Pad, Synth
from notes.engine.instruments.synth_guitar import SynthGuitar
from notes.engine.instruments.voiced_piano import PianoAnchor, VoicedPiano

__all__ = [
    "FM",
    "AcousticGuitar",
    "NylonGuitar",
    "Bass",
    "BassGuitar",
    "ClassicalGuitar",
    "Bell",
    "BowedString",
    "Cello",
    "CoupledPiano",
    "Piano",
    "PianoAnchor",
    "VoicedPiano",
    "Violin",
    "DrumKit",
    "EPiano",
    "ElectricGuitar",
    "ModalString",
    "ModalBowedString",
    "Lead",
    "Noise",
    "Pad",
    "Pluck",
    "RockKit",
    "SingleCoilGuitar",
    "SteelGuitar",
    "SpectralBank",
    "SpectralTone",
    "Synth",
    "SynthGuitar",
]
