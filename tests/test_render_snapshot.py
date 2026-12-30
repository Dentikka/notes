"""An edit while a score is rendering must not change its recorded provenance."""

import hashlib
import json

import pytest
from notes import cli

SOURCE = (
    b"from notes import Note, Song, Track, Piano\r\nsong=Song(Track('keys', Piano())(Note(60, .2, .5)), bpm=90)\r\n"
)
EDIT = SOURCE.replace(b"Note(60", b"Note(62")


def test_render_captures_script_and_revision_before_audio(tmp_path, monkeypatch):
    script = tmp_path / "song.py"
    script.write_bytes(SOURCE)
    out = tmp_path / "render"
    render = cli.render_score
    monkeypatch.setattr(cli, "_git_revision", lambda: "before")

    def edited(score, **kw):
        script.write_bytes(EDIT)
        monkeypatch.setattr(cli, "_git_revision", lambda: "after")
        return render(score, **kw)

    monkeypatch.setattr(cli, "render_score", edited)
    assert cli.main(["render", str(script), "-o", str(out), "--workers", "1", "--no-roll"]) == 0
    assert script.read_bytes() == EDIT
    assert (out / "song.py").read_bytes() == SOURCE
    meta = json.loads((out / "song.meta.json").read_text())
    assert meta["script_sha256"] == hashlib.sha256(SOURCE).hexdigest()
    assert meta["notes_git"] == "before"
    assert cli.Score.from_json((out / "song.ir.json").read_text()).events[0].pitch == 60


def test_stereo_stems_sum_back_to_the_mix(tmp_path):
    import numpy as np
    from notes.engine.audio import read_wav

    script = tmp_path / "duet.py"
    script.write_text("from notes import Song, Track, Note, Piano\n"
                      "song=Song(Track('L/keys', Piano(), pan=-.6)(Note(60, .4)) | "
                      "Track('L:keys', Piano(), pan=.5)(Note(67, .5)), bpm=100)\n")
    assert cli.main(["render", str(script), "--stems", "--workers", "1", "--no-roll", "--bits", "24"]) == 0
    mix, sr = read_wav(tmp_path / "duet.wav")
    info = json.loads((tmp_path / "duet.meta.json").read_text())["stems"]
    assert set(info["files"]) == {"L/keys", "L:keys"}
    assert len(set(info["files"].values())) == 2
    total = np.zeros_like(mix)
    for path in info["files"].values():
        assert (tmp_path / path).parent == tmp_path / "duet.stems"
        audio, rate = read_wav(tmp_path / path)
        assert rate == sr
        total += audio
    np.testing.assert_allclose(total/info["scale"], mix, atol=1.e-6)


def test_source_changed_during_load_is_rejected(tmp_path, monkeypatch):
    script = tmp_path / "song.py"
    script.write_bytes(SOURCE)
    load = cli.load_song

    def changed(path):
        result = load(path)
        path.write_bytes(EDIT)
        return result

    monkeypatch.setattr(cli, "load_song", changed)
    with pytest.raises(SystemExit, match="file changed"):
        cli.main(["render", str(script), "-o", str(tmp_path / "render"), "--no-roll"])
    assert not (tmp_path / "render").exists()
