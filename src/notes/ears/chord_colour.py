"""Fit one flatwound attack control from an isolated DI chord."""
import numpy as np
from scipy.signal import butter, sosfilt


def flatwound_preview(frets, onset, strength, sr=48000, *, string_gain_db=None, separate=False):
    """Render an isolated DI brush stroke using a detected StringOnsets gesture."""
    from dataclasses import replace

    from notes import SingleCoilGuitar, Song, Track, strum
    from notes.engine import render_score

    accent = 4. if onset.direction == "down" else -12.
    notes = strum(frets, 1.3, stroke="brush", vel=.75, accent_db=accent,
                  string_gain_db=string_gain_db, **onset.options(100))
    track = Track("electric", SingleCoilGuitar.flatwound(amplified=False))
    song = Song(track(notes.param(flatwound_bloom=strength)), bpm=100, sample_rate=sr, seed=411, loudness=None)
    score = song.compile()
    if separate:
        # Preserve event times and seeds. Trim variable release tails to the common gate.
        events = sorted(score.events, key=lambda e: -e.param("string"))
        size = round(.75*sr)
        return np.stack([render_score(replace(score, events=(e,))).audio.mean(axis=0)[:size] for e in events])
    return render_score(score).audio.mean(axis=0)


def fit_flatwound_bloom(reference, dry, bright, sr) -> float:
    """Compare mono DI takes with the same chord, timing and signal chain.

    dry and bright are synth previews with flatwound_bloom at 0 and 1.
    Allow leading silence and include 160 ms from the first contact in
    each take. Use .param(flatwound_bloom=result) on the original strum.
    No audio or absolute levels are retained.
    """
    if isinstance(sr, bool) or not isinstance(sr, (int, np.integer)) or not 8000 <= sr <= 192000:
        raise ValueError("expected integer sample rate in 8000..192000")
    high = butter(3, 1200, fs=sr, btype="high", output="sos")
    edges = np.rint(np.arange(9)*.020*sr).astype(int)

    def spectrum(audio):
        x = np.asarray(audio, dtype=float)
        if x.ndim != 1 or x.size < edges[-1] or not np.isfinite(x).all():
            raise ValueError("expected finite mono DI with at least 160 ms")
        peak = np.max(abs(x))
        if peak < 1.e-10:
            raise ValueError("silent chord")
        x = x/peak
        hop = round(sr*.001)
        power = np.mean(x[:x.size//hop*hop].reshape(-1, hop)**2, axis=1)
        start = int(np.argmax(power > .01*power.max()))*hop
        x = x[start:start+edges[-1]]
        if len(x) < edges[-1]:
            raise ValueError("need 160 ms after first contact")
        bands = np.stack([x, sosfilt(high, x)])
        levels = np.add.reduceat(bands**2, edges[:-1], axis=1)
        if np.any(levels[0] < 1.e-10):
            raise ValueError("need a sustained chord")
        return 10*np.log10(np.maximum(1.e-5, levels[1]/levels[0]))

    target, base, full = map(spectrum, (reference, dry, bright))
    change = full-base
    # Regularize toward zero if previews barely differ. Cap the influence
    # of frames containing unrelated pick noise or unmatched pitches.
    residual = np.clip(target-base, -6., 6.)
    return float(np.clip(change @ residual / (.5 + change @ change), 0., 1.))
