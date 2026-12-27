"""Built-in effects; importing this package registers them."""

from notes.engine.effects.body import Body
from notes.engine.effects.classical_pair import ClassicalPair
from notes.engine.effects.dynamics import Compressor
from notes.engine.effects.fader import Fader
from notes.engine.effects.pedal import PedalDrive
from notes.engine.effects.room import Room
from notes.engine.effects.space import Chorus, Delay, Reverb
from notes.engine.effects.spectral_guide import SpectralGuide
from notes.engine.effects.tone import EQ, Cabinet, Drive, Filter, GuitarAmp
from notes.engine.effects.two_stage import TwoStageDrive

__all__ = ["EQ", "Body", "Cabinet", "Chorus", "Compressor", "Delay", "Drive", "Fader", "Filter", "GuitarAmp",
           "ClassicalPair", "PedalDrive", "Reverb", "Room", "SpectralGuide", "TwoStageDrive"]
