"""The renderer: turns an IR `Score` into a stereo master.

Per track: every note becomes a mono voice, the voices are summed, the instrument's own
inserts run on the sum, the result is panned to stereo, gained, and passed through the
track's effects. The tracks are summed, the master is normalised to a loudness target and
peak-limited. Every voice gets its own seed derived from its content, so a render is
reproducible bit for bit and editing one phrase leaves the noise of the others unchanged.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from notes.engine.articulation import expression_curve
from notes.engine.audio import write_wav
from notes.engine.base import Instrument, RenderContext, Voice
from notes.engine.bow_phrase import bow_phrases
from notes.engine.cymbals import choke_times, earlier_grab
from notes.engine.dampers import damper_motions
from notes.engine.dsp import db_to_gain, stable_seed
from notes.engine.effects.spectral_guide import SpectralGuide
from notes.engine.grand_stereo import keyboard_side
from notes.engine.hi_hat import damp_plate, opening, pedal_motion
from notes.engine.instruments.coupled_piano import CoupledPiano
from notes.engine.instruments.orchestral import BowedString, Cello, Piano, Violin
from notes.engine.instruments.rock_drums import RockKit
from notes.engine.instruments.single_coil import SingleCoilGuitar
from notes.engine.instruments.steel import SteelGuitar
from notes.engine.instruments.strings import ElectricGuitar
from notes.engine.loudness import limiter_gain, lufs, peak_db
from notes.engine.open_strings import OpenStrings, extra_tail, hand_stops
from notes.engine.pick_return import pairs as pick_pairs
from notes.engine.pick_return import return_motion
from notes.engine.registry import build_effect, build_instrument
from notes.engine.restrike import PianoVoice, strikes
from notes.engine.shell_mics import send as send_shell
from notes.engine.snare_contact import contact_times, damp_earlier
from notes.engine.steel_link import LinkedPluck, links
from notes.engine.steel_stereo import steel_side
from notes.engine.sympathetic import StringBank
from notes.ir.score import NoteEvent, Score, TempoMap

__all__ = ["RenderResult", "render_score"]

_SILENCE = 1e-4  # about -80 dBFS: where the tail is trimmed


@dataclass(frozen=True)
class RenderResult:
    audio: np.ndarray
    sample_rate: int
    stats: dict[str, Any]
    stems: dict[str, np.ndarray] | None = None

    @property
    def duration(self) -> float:
        return self.audio.shape[1] / self.sample_rate

    def write(self, path: str | Path, bits: int = 16) -> Path:
        return write_wav(path, self.audio, self.sample_rate, bits, seed=int(self.stats.get("seed", 0)))


def _choke_cuts(groups: Mapping[int, str], events: Sequence[NoteEvent], *,
                group_for: Callable[[NoteEvent], str | None] | None = None) -> dict[int, Fraction]:
    """Index of each note that is cut short -> beat at which the next note of its group starts."""
    members: dict[str, list[int]] = {}
    for i, e in enumerate(events):
        group = groups.get(int(round(e.pitch))) if group_for is None else group_for(e)
        if group is not None:
            members.setdefault(group, []).append(i)
    cuts: dict[int, Fraction] = {}
    for idx in members.values():
        for pos, i in enumerate(idx):
            later = next((events[j].time for j in idx[pos + 1 :] if events[j].time > events[i].time), None)
            if later is not None:
                cuts[i] = later
    return cuts


def _render_voices(
    instrument: Instrument,
    events: Sequence[NoteEvent],
    tempo: TempoMap,
    ctx: RenderContext,
    n: int,
    track: str,
    offset: int = 0,
    *,
    choke_source: Instrument | None = None,
    palm_mute: bool | None = None,
    sustain_pedal: tuple[tuple[Fraction, float], ...] = (),
    drum_pair: np.ndarray | None = None,
    piano_side: np.ndarray | None = None,
) -> np.ndarray:
    """Sum of all voices into a buffer of `n` samples that starts `offset` samples into the song."""
    out = np.zeros(n)
    if isinstance(instrument, BowedString) and any(e.param('bow_group') is not None for e in events):
        fingerings = isinstance(instrument, Violin) and instrument.violin_model == "concert"
        events = bow_phrases(events, tempo, fingerings=fingerings, cello_fingerings=isinstance(instrument, Cello))
    choke = instrument if choke_source is None else choke_source
    plates = isinstance(instrument, RockKit) and instrument.hat_model != 'legacy'
    pedal = pedal_motion(events, tempo, ctx) if plates else ()
    grabs = choke_times(events) if isinstance(instrument, RockKit) else {}
    hands = contact_times(events, tempo, ctx) if isinstance(instrument, RockKit) else ()
    bank = None
    if isinstance(instrument, (Piano, CoupledPiano)) and instrument.sympathetic:
        bank = StringBank(instrument, events, sustain_pedal, tempo, ctx, n, offset)
    dampers = {}
    reopen = isinstance(instrument, Piano) and instrument.repeat_lift
    repeats = {}
    if isinstance(instrument, Piano):
        repeats = strikes(events, tempo, ctx.sr, instrument.restrike, instrument.repetition_damping,
                          instrument.hammer_reset, instrument.repeat_touch, instrument.rapid_touch,
                          instrument.escapement, sustain_pedal, forte_reset=instrument.forte_reset)
    if sustain_pedal or reopen:
        if not isinstance(instrument, (Piano, CoupledPiano)):
            raise ValueError('sustain_pedal requires Piano, VoicedPiano or CoupledPiano')
        horizon = max((instrument.release_time_for(dict(e.params)) for e in events), default=0.)
        dampers = damper_motions(events, sustain_pedal, tempo, horizon, reopen=reopen)
    cuts = _choke_cuts(choke.choke_groups(), events,
                       group_for=lambda event: choke.choke_group_for(event.pitch, dict(event.params)))
    hand_stops(instrument, events, cuts)
    arrivals, departures = {}, {}
    if isinstance(instrument, SteelGuitar) and instrument.linked_stops:
        arrivals, departures = links(events, tempo, ctx, cuts, max_gap=instrument.legato_gap)
    if isinstance(instrument, SingleCoilGuitar) and instrument.linked_stops:
        arrivals, departures = links(events, tempo, ctx, cuts, electric=True)
    returns = pick_pairs(events, tempo) if isinstance(instrument, SingleCoilGuitar) and instrument.pick_return else {}
    held = departures if isinstance(instrument, SteelGuitar) and instrument.legato_gap > .025 else ()
    idle = OpenStrings(instrument, events, tempo, ctx, n, offset, cuts, held) if extra_tail(instrument) else None
    seen: dict[tuple[Fraction, float], int] = {}
    for i, e in enumerate(events):
        start_s = tempo.seconds(e.time)
        dup = seen.get((e.time, e.pitch), 0)
        seen[(e.time, e.pitch)] = dup + 1
        # Select a bus only after computing cross-bus string cuts and seed indices.
        if palm_mute is not None and bool(e.param('palm_mute')) != palm_mute:
            continue
        seed = stable_seed(ctx.seed, track, str(e.time), e.pitch, dup)
        rng = np.random.default_rng(seed)
        if bank is not None and not e.vel:
            continue
        voice = Voice(
            freq=ctx.a4 * 2.0 ** ((e.pitch - 69.0) / 12.0),
            pitch=e.pitch,
            dur=tempo.seconds(e.end) - start_s,
            vel=e.vel,
            params=dict(e.params),
            damper_motion=dampers.get(i, ()),
        )
        if i in repeats:
            voice = PianoVoice(**vars(voice), strike=repeats[i])
        elif i in arrivals or i in departures:
            voice = LinkedPluck(**vars(voice), incoming=arrivals.get(i), outgoing=departures.get(i))
        lead, wave = instrument.voice_with_lead(voice, ctx, rng)
        if i in returns:
            wave = return_motion(wave, voice, ctx, *returns[i], instrument.pick_return, seed)
        if grabs:
            wave = earlier_grab(wave, e, grabs, tempo, ctx)
        if hands:
            wave = damp_earlier(wave, e, ctx.samples(start_s), hands, ctx.sr)
        if plates:
            wave = damp_plate(wave, ctx.sr, ctx.samples(start_s), opening(e.pitch, voice.params), pedal)
        expression = expression_curve(voice.params, len(wave), ctx.sr)
        if expression is not None:
            wave = wave*expression
            if lead is not None and len(expression):
                lead = lead*expression[0]
        if 'source_gain_db' in voice.params:
            source_gain_db = float(voice.params['source_gain_db'])
            if not np.isfinite(source_gain_db) or not -120 <= source_gain_db <= 120:
                raise ValueError('source_gain_db must be finite and between -120 and 120 dB')
            if source_gain_db:
                wave = wave*db_to_gain(source_gain_db)
                if lead is not None:
                    lead = lead*db_to_gain(source_gain_db)
        if i in departures:
            link = departures[i]
            wave = wave[:link.offset+link.length]
        elif i in cuts:
            keep = ctx.samples(tempo.seconds(cuts[i]) - start_s)
            if keep < len(wave):
                wave = wave[:keep].copy()
                ramp = min(keep, ctx.samples(0.005))
                if ramp:
                    wave[keep - ramp :] *= np.linspace(1.0, 0.0, ramp)
        start = ctx.samples(start_s) - offset
        if lead is not None and len(lead):
            if len(lead) > ctx.samples(instrument.lead_time()):
                raise ValueError('voice preparation exceeds lead_time')
            # At the start of the score clip the prefix on the left. Never
            # borrow negative indices from the end or move the main attack.
            left = max(0, start-len(lead))
            right = min(n, start)
            if right > left:
                part = lead[len(lead)+left-start:len(lead)+right-start]
                if start < len(lead):
                    ramp = min(len(part), ctx.samples(.001))
                    part = part.copy()
                    part[:ramp] *= np.linspace(0., 1., ramp)
                out[left:right] += part
        end = min(n, start + len(wave))
        if end > start:
            out[start:end] += wave[: end - start]
            if piano_side is not None:
                piano_side[start:end] += keyboard_side(wave[:end-start], ctx.sr, e.pitch, instrument.keyboard_spread,
                                                       instrument.pair_profile)
            if bank is not None:
                bank.excite(start, round(e.pitch), wave[:end-start], seed)
            if idle is not None:
                idle.excite(start, wave[:end-start], e.param('legato', False), e)
            if drum_pair is not None:
                send_shell(drum_pair, start, wave[:end-start], e, instrument, ctx.sr)
    if idle is not None:
        out += idle.render(out)
    if bank is not None:
        if instrument.resonance_only:
            return bank.render()
        out += bank.render()
    return out


def _pan(x: np.ndarray, pan: float) -> np.ndarray:
    """Constant-power pan for mono input, balance for stereo input."""
    if x.shape[0] == 1:
        theta = (pan + 1.0) * np.pi / 4.0
        return np.vstack([np.cos(theta) * x[0], np.sin(theta) * x[0]])
    return x * np.array([[min(1.0, 1.0 - pan)], [min(1.0, 1.0 + pan)]])


def _trim(x: np.ndarray, sr: int, keep: int) -> np.ndarray:
    """Cut the silent tail (never before `keep` samples) and fade the last 30 ms."""
    loud = np.flatnonzero(np.max(np.abs(x), axis=0) > _SILENCE)
    end = min(x.shape[1], max(keep, (int(loud[-1]) + 1) if loud.size else 0) + int(0.05 * sr))
    return _fade_end(x[:, :end].copy(), sr)


def _fade_end(y, sr):
    end = y.shape[1]
    ramp = min(end, int(0.03 * sr))
    if ramp:
        y[:, end - ramp :] *= np.linspace(1.0, 0.0, ramp)
    return y


def _render_track(score: Score, name: str) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Render one track over its active span: (start sample, stereo float32 stem, raw stats).

    The buffer runs from the first onset to the last gate plus the instrument's release and
    the effects' tails, so a track that plays only in the outro costs only the outro.
    """
    spec = score.track(name)
    tempo = score.tempo_map()
    ctx = RenderContext(sr=score.sample_rate, bpm=tempo.bpm_at(0), a4=score.a4, seed=score.seed, tempo=score.tempo)
    events = score.events_of(name)
    instrument = build_instrument(spec.instrument)
    inserts = instrument.inserts()
    effects = [build_effect(f) for f in spec.fx]
    release = max((instrument.release_time_for(dict(e.params)) for e in events), default=instrument.release_time())
    tail = release + extra_tail(instrument) + sum(f.tail(ctx) for f in (*inserts, *effects)) + 0.05
    first = min((tempo.seconds(e.time) for e in events), default=0.0)
    last = max((tempo.seconds(e.end) for e in events), default=0.0)
    offset = max(0, ctx.samples(first)-ctx.samples(instrument.lead_time()))
    n = ctx.samples(last + tail) - offset + 1
    ctx = replace(ctx, offset=offset)

    def process(fx, wave, *, open_only=False):
        if isinstance(fx, SpectralGuide) and fx.active:
            choke = instrument if getattr(instrument, 'damp_replucks', False) else None
            guide = _render_voices(fx.bank, events, tempo, ctx, n, name, offset,
                                   choke_source=choke, palm_mute=False if open_only else None)[None, :]
            for insert in fx.bank.inserts():
                guide = insert.process(guide, ctx)
            return fx.process(wave, ctx, guide=guide)
        return fx.process(wave, ctx)

    split = (isinstance(instrument, ElectricGuitar) and not instrument.guide_muted
             and instrument.pickup_guide is not None and instrument.pickup_guide.active
             and any(e.param('palm_mute') for e in events))
    pair = None
    if isinstance(instrument, RockKit) and (instrument.shell_overheads or instrument.shell_ambience):
        pair = np.zeros((2, n))
    side = None
    if (isinstance(instrument, Piano) and instrument.stereo_width
            and not instrument.resonance_only and abs(spec.pan) < 1):
        side = np.zeros(n)
    x = _render_voices(instrument, events, tempo, ctx, n, name, offset, palm_mute=False if split else None,
                       sustain_pedal=spec.sustain_pedal, drum_pair=pair, piano_side=side)[None, :]
    muted = _render_voices(instrument, events, tempo, ctx, n, name, offset, palm_mute=True)[None, :] if split else None
    for fx in inserts:
        if muted is not None and fx is instrument.pickup_guide:
            x = process(fx, x, open_only=True) + muted
            muted = None
        else:
            x = process(fx, x)
            if muted is not None:  # Both branches pass through the same linear pickup filter.
                muted = process(fx, muted)
    if isinstance(instrument, SteelGuitar) and instrument.stereo_width and abs(spec.pan) < 1:
        side = steel_side(x[0], ctx.sr)
    if pair is not None:
        # Preserve the original constant-power pan on the close feed.
        pair = _pan(pair, spec.pan) * np.sqrt(.5)
        x = _pan(x, spec.pan) + pair
        x *= db_to_gain(spec.gain_db)
    else:
        x = _pan(x, spec.pan) * db_to_gain(spec.gain_db)
    if side is not None:
        side *= instrument.stereo_width * np.cos((1.+abs(spec.pan))*np.pi/4.) * db_to_gain(spec.gain_db)
        x[0] -= side
        x[1] += side
    for fx in effects:
        x = process(fx, x)
    stats = {"notes": len(events), "lufs": lufs(x, score.sample_rate), "peak_dbfs": peak_db(x)}
    return offset, x.astype(np.float32), stats


def _import_modules(modules: Sequence[str]) -> None:
    """Worker initializer: import the modules that register the score's instruments and effects."""
    for module in modules:
        importlib.import_module(module)


def _registering_modules(score: Score) -> list[str] | None:
    """Modules a fresh process must import to rebuild the score's instruments and effects.

    None when some class lives in a script (``__main__`` or a runpy namespace) that a worker
    cannot import; such scores render in-process.
    """
    classes = {type(build_instrument(t.instrument)) for t in score.tracks}
    classes |= {type(build_effect(f)) for t in score.tracks for f in t.fx}
    modules = sorted({c.__module__ for c in classes})
    return None if any(m.startswith("__") for m in modules) else modules


def render_score(score: Score, workers: int = 1, *, keep_stems: bool = False) -> RenderResult:
    """Render a score to a stereo master plus statistics (loudness, peaks, per-track levels).

    With keep_stems, each named track has the mix length, effects, shared
    limiter curve and final fade. Their sum recovers the floating-point mix.

    Tracks are independent until the master bus, so with `workers` > 1 they render in
    separate processes. Stems are summed in track order either way: the output is identical
    for any number of workers.
    """
    started = time.perf_counter()
    captures = {} if keep_stems else None
    sr = score.sample_rate
    song_n = int(round(score.duration_seconds() * sr)) + 1
    names = [t.name for t in score.tracks]
    modules = _registering_modules(score) if workers > 1 and len(names) > 1 else None
    if modules is None:
        workers = 1
        results = (_render_track(score, name) for name in names)
        pool = None
    else:
        pool = ProcessPoolExecutor(
            max_workers=min(workers, len(names)), initializer=_import_modules, initargs=(modules,)
        )
        results = pool.map(_render_track, [score] * len(names), names)
    mix = np.zeros((2, song_n))
    track_stats: dict[str, dict[str, Any]] = {}
    try:
        for name, (offset, stem, raw) in zip(names, results, strict=True):
            end = offset + stem.shape[1]
            if end > mix.shape[1]:
                mix = np.pad(mix, ((0, 0), (0, end - mix.shape[1])))
            mix[:, offset:end] += stem
            if captures is not None:
                captures[name] = (offset, stem)
            track_stats[name] = raw
    finally:
        if pool is not None:
            pool.shutdown()
    raw_lufs = lufs(mix, sr)
    target = score.master.get("loudness")
    gain_db = target - raw_lufs if target is not None and np.isfinite(raw_lufs) else 0.0
    master = db_to_gain(gain_db)
    mix *= master
    gain, reduction = limiter_gain(mix, sr, float(score.master.get("ceiling", -1.0)))
    if gain is not None:
        mix *= gain
    mix = _trim(mix, sr, song_n - 1)
    stems = None
    if captures is not None:
        stems = {}
        for name in names:
            offset, stem = captures.pop(name)
            aligned = np.zeros_like(mix)
            length = min(stem.shape[1], mix.shape[1]-offset)
            if length > 0:
                aligned[:, offset:offset+length] = stem[:, :length]
            aligned *= master
            if gain is not None:
                aligned *= gain[:mix.shape[1]]
            stems[name] = _fade_end(aligned, sr)
    stats = {
        "duration_s": round(mix.shape[1] / sr, 3),
        "lufs": round(lufs(mix, sr), 2),
        "peak_dbfs": round(peak_db(mix), 2),
        "master_gain_db": round(gain_db, 2),
        "limiter_db": round(reduction, 2),
        "tracks": {
            name: {
                "notes": t["notes"],
                "lufs_in_mix": round(t["lufs"] + gain_db, 2),
                "peak_dbfs_in_mix": round(t["peak_dbfs"] + gain_db, 2),
            }
            for name, t in track_stats.items()
        },
        "render_s": round(time.perf_counter() - started, 2),
        "workers": workers,
        "seed": score.seed,
    }
    return RenderResult(mix, sr, stats, stems)
