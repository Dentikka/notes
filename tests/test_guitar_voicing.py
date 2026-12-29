import json

import numpy as np
import pytest
from notes.cli import main
from notes.ears.guitar_voicing import GuitarVoicingModel
from notes.engine import write_wav

SR = 24000


def chord(keys, even):
    t = np.arange(round(SR*1.25))/SR
    y = np.zeros_like(t)
    for i, key in enumerate(keys):
        age = np.maximum(0., t-.05*i)
        phase = 2*np.pi*440*2**((key-69)/12)*age
        y += (np.sin(phase)+even*np.sin(2*phase)+.12*np.sin(3*phase))*np.exp(-1.3*age)
    return y


def test_voicing_without_pitch_labels():
    model = GuitarVoicingModel()
    for keys in [(52, 59, 63), (45, 50, 54, 60)]:
        result = model.detect(chord(keys, .3), SR)
        assert result.pitches == keys
        assert all(len(shape) == 6 for shape in result.shapes)
        assert result == model.detect(-.12*chord(keys, .3), SR)
    assert model.detect(chord([52], .4), SR) is None


def test_alternate_string_sets():
    low = (12, 14, 13, None, None, None)
    high = (None, None, 2, 4, 4, None)
    keys = (52, 59, 63)
    model = GuitarVoicingModel.fit([(low, chord(keys, .8)), (high, chord(keys, .07))], SR)
    model = GuitarVoicingModel.from_dict(json.loads(json.dumps(model.to_dict(), allow_nan=False)))
    assert model.detect(chord(keys, .65), SR).frets == low
    assert model.detect(chord(keys, .09), SR).frets == high


def test_dominant_twelfth_can_be_a_separate_string():
    model = GuitarVoicingModel()
    keys = (42, 52, 58)
    x = chord(keys, .25)
    assert model.detect(x, SR).pitches == keys
    y = x+2.5*chord([61], .15)
    assert model.detect(y, SR).pitches == (*keys, 61)


def test_invalid_takes():
    for shape in [(None,)*6, (0,)*5, (0, 0, 0, 0, 5, 0)]:
        with pytest.raises(ValueError):
            GuitarVoicingModel.fit([(shape, chord([52], .2))], SR)
    with pytest.raises(ValueError):
        GuitarVoicingModel.fit([], SR)
    for audio in [np.zeros(SR), np.ones(10), np.full(SR, np.nan)]:
        with pytest.raises(ValueError):
            GuitarVoicingModel().detect(audio, SR)


def test_guitar_chord_cli(tmp_path, capsys):
    audio = chord((52, 59, 63), .2)
    path = tmp_path / "strike.wav"
    write_wav(path, audio[None, :]*.15, SR, 24)
    profile = GuitarVoicingModel.fit([((None, None, 2, 4, 4, None), audio)], SR)
    bank = tmp_path / "guitar.json"
    bank.write_text(json.dumps(profile.to_dict()), encoding="utf-8")
    assert main(["guitar-chord", str(path), "--profile", str(bank)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["frets"] == [None, None, 2, 4, 4, None]
    assert result["pitches"] == [52, 59, 63]
    assert result["direction"] == "down"
    assert len(result["contacts_ms"]) == 3
    assert "flatwound_bloom" not in result
    assert main(["guitar-chord", str(path), "--profile", str(bank), "--fit-bloom"]) == 0
    fitted = json.loads(capsys.readouterr().out)
    assert 0. <= fitted.pop("flatwound_bloom") <= 1.
    assert fitted == result
    assert main(["guitar-chord", str(path), "--profile", str(bank), "--fit-balance"]) == 0
    balanced = json.loads(capsys.readouterr().out)
    assert balanced["stroke"] == "brush" and balanced["accent_db"] == 4.
    assert 0. <= balanced["flatwound_bloom"] <= 1.
    gains = balanced["string_gain_db"]
    assert len(gains) == 6 and gains[0] == gains[1] == gains[5] == 0.
    assert max(map(abs, gains)) <= 6.
