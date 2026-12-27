import pytest
from notes import BassGuitar, ElectricGuitar, Note, PedalDrive, RockKit, SingleCoilGuitar, Song, Track
from notes.export.midi import write_midi
from notes.performance import read_midi_performance


@pytest.mark.parametrize('cls', [ElectricGuitar, SingleCoilGuitar])
@pytest.mark.parametrize(('kwargs', 'program'), [
    ({'amplified': False}, 27), ({'drive': .1}, 27), ({'drive': .8}, 30),
    ({'drive_stage': PedalDrive.preset('overdrive'), 'drive': .1}, 29),
    ({'drive_stage': PedalDrive.preset('distortion')}, 30),
    ({'program': 25, 'amplified': False}, 25),
])
def test_guitar_program_and_rock_kit_channel(tmp_path, cls, kwargs, program):
    part = (Track('lead', cls(**kwargs))(Note(64, 1)) |
            Track('kit', RockKit())(Note(36, .25)) |
            Track('bass', BassGuitar())(Note(40, 1)))
    path = write_midi(Song(part).compile(), tmp_path/'trio.mid')
    midi = path.read_bytes()
    assert bytes([0xc0, program]) in midi
    assert bytes([0xc1, 33]) in midi
    assert bytes([0xc9]) not in midi
    assert {n.pitch: n.channel for n in read_midi_performance(path).notes} == {64: 0, 40: 1, 36: 9}
