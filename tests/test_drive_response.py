import numpy as np
import pytest

from notes.ears import DriveResponse, drive_response


def signal(sr, components, frequency=220.0, seconds=0.6):
    t = np.arange(round(seconds * sr)) / sr
    return sum(a * np.sin(2 * np.pi * t * frequency * (k + 1)) for k, a in enumerate(components))


@pytest.mark.parametrize("rate", [16000, 22050, 44100, 48000, 96000])
def test_spectrum_and_level_have_separate_units(rate):
    x = signal(rate, (1.0, 0.4, 0.25, 0.12, 0.1, 0.05))
    obs = drive_response(x, -0.25 * x, rate, 220.0)
    assert isinstance(obs, DriveResponse) and obs.output_db.shape == (3, 6)
    np.testing.assert_allclose(obs.gain_db, 20 * np.log10(0.25), atol=0.0001)
    np.testing.assert_allclose(obs.redistribution_db, 0.0, atol=0.0001)
    np.testing.assert_allclose(obs.edge_change_db, 0.0, atol=0.0001)
    np.testing.assert_allclose(obs.input_db[:, 2] - obs.input_db[:, 0], 20 * np.log10(0.25), atol=0.03)


def test_refine_on_dry_only_and_track_even_harmonic():
    x = signal(48000, (1.0, 0.04, 0.05), frequency=336.0)
    y = signal(48000, (0.1, 0.4, 0.06), frequency=336.0)
    z = drive_response(x, y, 48000, 330.0)
    np.testing.assert_array_less(np.abs(z.fundamental_hz - 336.0), 1.8)
    np.testing.assert_allclose(z.output_db[:, 1] - z.output_db[:, 0], 20 * np.log10(4.0), atol=0.03)
    assert np.min(z.redistribution_db[:, 1]) > 25
    assert np.array_equal(z.fundamental_hz, drive_response(x, x, 48000, 330.0).fundamental_hz)


def test_batched_windows_have_identical_coordinates():
    x = signal(96000, (1.0, 0.35, 0.17, 0.1), seconds=1.2)
    ts = np.arange(0.0, 0.61, 0.05)
    a = drive_response(x, np.tanh(x * 4), 96000, 220.0, window=0.5, starts=ts)
    for k in (0, 7, len(ts) - 1):
        b = drive_response(x, np.tanh(x * 4), 96000, 220.0, window=0.5, starts=[ts[k]])
        np.testing.assert_array_equal(a.redistribution_db[k], b.redistribution_db[0])


@pytest.mark.parametrize(
    "bad",
    [
        dict(sr=True),
        dict(sr=8000),
        dict(frequency=0.0),
        dict(frequency=np.nan),
        dict(frequency=2200.0, harmonics=20),
        dict(harmonics=True),
        dict(harmonics=1),
        dict(starts=()),
        dict(starts=[-0.1]),
        dict(starts=[0.2, 0.2]),
        dict(starts=[0.56]),
        dict(window=0.01),
        dict(window=True),
    ],
)
def test_bad_arguments(bad):
    x = signal(48000, [1.0])
    with pytest.raises(ValueError):
        drive_response(x, x, **{"sr": 48000, "frequency": 220.0, **bad})


def test_reject_silence_bad_buffers_and_nonfinite_data():
    x = signal(48000, [1.0])
    for a in (np.zeros_like(x), np.ones_like(x), np.vstack([x, x]), x[:-1], x * np.nan):
        with pytest.raises(ValueError):
            drive_response(a, x, 48000, 220.0)
        with pytest.raises(ValueError):
            drive_response(x, a, 48000, 220.0)
