"""Two saturating stages with a frequency-dependent interstage path.

Effective operating points fitted to the isolated IDMT-GTR2 strokes in
ToneTwist AFx (Marco Comunità, CC BY-NC 4.0). See tools/two_stage_audit.py.
This is a behavioural model. It stores only scalar controls.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import chain

import numpy as np
from scipy.signal import lfilter, resample_poly

from notes.engine.base import Effect, RenderContext
from notes.engine.dsp import db_to_gain, filt
from notes.engine.effects.pedal import _integrated
from notes.engine.registry import register_effect

# Input shelves, preamp, interstage coupling, limiter and output shelves.
_FIELDS = (
    "first_gain_db",
    "input_hz",
    "bass_db",
    "bass_hz",
    "body_db",
    "body_hz",
    "bandwidth_hz",
    "first_bias",
    "coupling_hz",
    "coupling",
    "second_gain_db",
    "second_bias",
    "parallel",
    "low_hz",
    "low_db",
    "mid_hz",
    "mid_db",
    "cutoff_hz",
    "output_hz",
    "trim_db",
)
_TABLE = {
    "rodent_mild": (
        28.1407591,
        12.2592639,
        4.4741419,
        1472.7594439,
        -4.5619639,
        213.7299621,
        17999.9999978,
        -0.173133,
        2009.0592861,
        0.9188305,
        25.2544061,
        -0.370662,
        0.141737,
        598.1860148,
        2.0219164,
        2927.1668419,
        2.689787,
        6888.3673072,
        20.1511333,
        -21.0270129,
    ),
    "rodent_normal": (
        41.680514,
        24.8018097,
        -10.4457557,
        6499.9994206,
        3.618791,
        1288.5128759,
        18000,
        -0.3213282,
        758.8474664,
        0.8718731,
        20.0711472,
        -0.667719,
        0.1141706,
        240.7164729,
        2.3350608,
        3118.2312312,
        6.9142574,
        17000,
        26.707944,
        -25.072701,
    ),
    "rodent_hard": (
        34.5921297,
        26.9669788,
        -7.3049944,
        3233.0033714,
        3.978795,
        29.4166431,
        1945.5898505,
        -0.246552,
        10.0001805,
        1.1,
        24.9919154,
        0.597815,
        0.1103851,
        1627.1026329,
        2.2180558,
        2786.0640303,
        -0.5608333,
        4855.1489004,
        24.1465935,
        -19.7590177,
    ),
    "drop_normal": (
        36.3673747,
        4.5582559,
        -6.1040777,
        6500,
        -7.7716119,
        96.5526677,
        18000,
        0.5263958,
        475.841593,
        0.9795357,
        34,
        0.4576793,
        0.0180217,
        383.2522161,
        7.9050722,
        2625.7791593,
        -0.0808292,
        5699.643621,
        14.6591254,
        -15.7303135,
    ),
    "drop_soft": (
        30.2721214,
        5.4896031,
        3.9871077,
        260.4733717,
        -16.315998,
        196.0826687,
        18000,
        0.6318676,
        945.1612434,
        0.9293599,
        28.8100778,
        0.4757851,
        0.033487,
        319.2655518,
        7.9497067,
        3856.6243387,
        7.0449626,
        17000,
        59.6038732,
        -22.0098625,
    ),
    "drop_tense": (
        35.9839219,
        4.1565897,
        -6.190028,
        6492.995066,
        -6.8805649,
        95.9278197,
        17966.7621747,
        0.4922623,
        449.2120028,
        0.9804264,
        34,
        0.4689325,
        0.0071774,
        395.0995894,
        7.6490804,
        5689.9339508,
        4.1973332,
        6826.9891083,
        19.3063034,
        -17.7472028,
    ),
}


def _context(blocks, guard):
    """Add neighboring samples for finite-support operations only.

    The first and last samples keep the same zero-extension convention
    as scipy.signal.resample_poly on the entire stream.
    """
    it = iter(blocks)
    current = next(it)
    left = current[..., :0]
    for after in chain(it, (None,)):
        right = after[..., :guard] if after is not None else current[..., :0]
        yield np.concatenate((left, current, right), axis=-1), left.shape[-1], current.shape[-1]
        left = current[..., -guard:].copy()
        current = after


class _Filters:
    """Independent per-channel pole memory, local to one offline render."""

    def __init__(self, rate):
        self.rate = rate
        self.states = {}

    def lowpass(self, index, x, hz):
        k = np.tan(np.pi * min(hz / self.rate, 0.45))
        b = k / (1.0 + k)
        if index not in self.states:
            self.states[index] = np.zeros((*x.shape[:-1], 1))
        y, self.states[index] = lfilter([b, b], [1.0, 2.0 * b - 1.0], x, axis=-1, zi=self.states[index])
        return y

    def shelf(self, index, x, f, db):
        return x + (db_to_gain(db) - 1.0) * self.lowpass(index, x, f)

    def rodent_filter(self, x, position):
        """Replace the centre filter pole while preserving the nonlinear stages."""
        if position == .5:
            return x
        # Relative transfer fitted to the same 36 ToneTwist DI strokes
        # with distortion at 5 and filter at 0, 5 and 10. Interpolate
        # in log frequency, using the original 4x48 kHz reference warp.
        amount = abs(2.*position - 1.)
        endpoint, trim = (24281.68, .225) if position < .5 else (649.95, -.612)
        reference = 192000.
        centre = np.tan(np.pi * 3608.48 / reference)
        ratio = (np.tan(np.pi * endpoint / reference) / centre)**amount
        hz = self.rate / np.pi * np.arctan(centre * ratio * reference / self.rate)
        low = self.lowpass(9, x, hz)
        return db_to_gain(amount*trim) * (ratio*x + (1.-ratio)*low)


@register_effect("two_stage_drive")
@dataclass(frozen=True, kw_only=True)
class TwoStageDrive(Effect):
    """AC-coupled guitar distortion with separate preamp and clipping gains.

    Each shelf adds its stated gain below its corner. "coupling" sets
    the fraction of a slow interstage voltage removed before clipping.
    "parallel" feeds some of this filtered preamp into the output path.
    input_db sets the level driving both stages. trim_db is the final
    output gain. Use the factories for the six measured settings.
    filter_position adds the Rodent output control, from 0 (bright)
    to 1 (dark). The default .5 leaves all preset responses unchanged.
    bias_tracking varies clipping asymmetry with the recent drive level.
    dynamics (0..1) restores part of the clean string's attack and decay
    after both clipping stages. One envelope controls both channels.
    low_relief (0..1) cuts up to 16 dB below 390 Hz before clipping
    and applies the inverse shelf afterwards, leaving room for upper strings.
    output_stage (0..1) blends in asymmetric output saturation and AC
    coupling before the final trim. Calibrated for the normal Rodent at 5.
    tail_dynamics (0..1) returns lost decay relative to the most recent
    string attack without boosting the pick or changing either clipping stage.
    """

    first_gain_db: float = _TABLE["rodent_normal"][0]
    input_hz: float = _TABLE["rodent_normal"][1]
    bass_db: float = _TABLE["rodent_normal"][2]
    bass_hz: float = _TABLE["rodent_normal"][3]
    body_db: float = _TABLE["rodent_normal"][4]
    body_hz: float = _TABLE["rodent_normal"][5]
    bandwidth_hz: float = _TABLE["rodent_normal"][6]
    first_bias: float = _TABLE["rodent_normal"][7]
    coupling_hz: float = _TABLE["rodent_normal"][8]
    coupling: float = _TABLE["rodent_normal"][9]
    second_gain_db: float = _TABLE["rodent_normal"][10]
    second_bias: float = _TABLE["rodent_normal"][11]
    parallel: float = _TABLE["rodent_normal"][12]
    low_hz: float = _TABLE["rodent_normal"][13]
    low_db: float = _TABLE["rodent_normal"][14]
    mid_hz: float = _TABLE["rodent_normal"][15]
    mid_db: float = _TABLE["rodent_normal"][16]
    cutoff_hz: float = _TABLE["rodent_normal"][17]
    output_hz: float = _TABLE["rodent_normal"][18]
    trim_db: float = _TABLE["rodent_normal"][19]
    input_db: float = 0.0
    polarity: int = 1
    filter_position: float = .5
    bias_tracking: float = 0.
    dynamics: float = 0.
    low_relief: float = 0.
    output_stage: float = 0.
    tail_dynamics: float = 0.

    def __post_init__(self):
        if isinstance(self.polarity, bool) or not isinstance(self.polarity, int) or self.polarity not in (-1, 1):
            raise ValueError("polarity must be -1 or 1")
        for key in (*_FIELDS, "input_db", "filter_position", "bias_tracking", "dynamics",
                    "low_relief", "output_stage", "tail_dynamics"):
            if key.endswith("_hz"):
                bounds = (3.0, 20000.0)
            elif key == "bias_tracking":
                bounds = (-2., 2.)
            elif key.endswith("_bias"):
                bounds = (-3.0, 3.0)
            elif key in ("first_gain_db", "second_gain_db"):
                bounds = (-24.0, 80.0)
            elif key in ("trim_db", "input_db"):
                bounds = (-80.0, 24.0)
            elif key.endswith("_db"):
                bounds = (-36.0, 24.0)
            else:
                bounds = (0.0, 1.1) if key == "coupling" else (0.0, 1.0)
            value = getattr(self, key)
            lo, hi = bounds
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not lo <= value <= hi
            ):
                raise ValueError(f"{key} must be finite in [{lo}, {hi}]")
            object.__setattr__(self, key, float(value))

    def to_spec(self):
        spec = super().to_spec()
        if self.filter_position == .5:
            spec.pop("filter_position")
        if not self.bias_tracking:
            spec.pop("bias_tracking")
        if not self.dynamics:
            spec.pop("dynamics")
        if not self.low_relief:
            spec.pop("low_relief")
        if not self.output_stage:
            spec.pop("output_stage")
        if not self.tail_dynamics:
            spec.pop("tail_dynamics")
        return spec

    def match_input(self, dry, sr, *, target_db=-19.5):
        """Return a static input trim for an entire dry part after pan and gain.

        Match median active 100 ms RMS to the Rodent calibration level.
        Use a shared trim across channels and ignore rests more than 30 dB
        below the strongest block. The returned preset retains note dynamics.
        """
        x = np.asarray(dry, dtype=float)
        if type(sr) is not int or sr < 8000 or x.ndim not in (1, 2) or not x.size or not np.isfinite(x).all():
            raise ValueError("expected finite mono or channels-first audio and sample rate >= 8000")
        if isinstance(target_db, bool) or not isinstance(target_db, (int, float)) or not -80 <= target_db <= 0:
            raise ValueError("target_db must be in [-80, 0]")
        n = min(round(sr * .1), x.shape[-1])
        blocks = x[..., :x.shape[-1] // n * n].reshape(-1, x.shape[-1] // n, n)
        rms = np.sqrt(np.mean(blocks**2, axis=2)).max(axis=0)
        if rms.max() < 1.e-9:
            raise ValueError("cannot calibrate from silence")
        level = 20 * np.log10(np.maximum(rms, 1.e-12))
        active = level[level > level.max() - 30.]
        return replace(self, input_db=float(np.clip(target_db - np.median(active), -80., 24.)))

    @classmethod
    def rodent(cls, mode="normal", **overrides):
        """Normal switch with distortion at 3, 5 or 10.

        filter_position was calibrated at distortion 5. Other modes
        apply the same relative change after the second stage.
        """
        if mode not in ("mild", "normal", "hard"):
            raise ValueError("rodent mode must be mild, normal or hard")
        params = dict(zip(_FIELDS, _TABLE["rodent_" + mode], strict=True))
        return cls(**{**params, **overrides})

    @classmethod
    def drop_kick(cls, mode="normal", **overrides):
        """Tone and gain at 5. The recorded output has inverted polarity."""
        if mode not in ("normal", "soft", "tense"):
            raise ValueError("drop_kick mode must be normal, soft or tense")
        params = dict(zip(_FIELDS, _TABLE["drop_" + mode], strict=True))
        return cls(**{**params, "polarity": -1, **overrides})

    def tail(self, ctx):
        return max(0.36 if self.output_stage else 0.12, 1.8 / min(self.input_hz, self.output_hz, self.coupling_hz))

    def process(self, x: np.ndarray, ctx: RenderContext) -> np.ndarray:
        return self._process(x, ctx, factor=4)

    def _process(self, x, ctx, *, factor, block=32768):
        """Chunk by time so long scores never allocate a full oversampled track."""
        if not x.size:
            return x.copy()
        if block < 12 or factor < 1:
            raise ValueError("block must be at least 12 samples and factor must be positive")
        dry_input = x
        if self.low_relief:
            x = filt(x, "lowshelf", 390., ctx.sr, gain_db=-16.*self.low_relief)
        # scipy's default polyphase FIR has a ten-input-sample radius.
        filters = _Filters(ctx.sr * factor)
        first_gain = db_to_gain(self.first_gain_db)
        second_gain = db_to_gain(self.second_gain_db)
        pad = db_to_gain(self.input_db)
        gain = self.polarity * db_to_gain(self.trim_db)

        def voltage():
            parts = (x[..., i : i + block] for i in range(0, x.shape[-1], block))
            for part, left, n in _context(parts, 12):
                u = resample_poly(part.astype(float) * pad, factor, 1, axis=-1)[
                    ..., left * factor : (left + n) * factor
                ]
                u = u - filters.lowpass(0, u, self.input_hz)
                u = filters.shelf(1, u, self.bass_hz, self.bass_db)
                u = filters.shelf(2, u, self.body_hz, self.body_db)
                u = filters.lowpass(3, u, self.bandwidth_hz)
                a = np.tanh(first_gain * u + self.first_bias) - np.tanh(self.first_bias)
                v = a - self.coupling * filters.lowpass(4, a, self.coupling_hz)
                if self.bias_tracking:
                    level = filters.lowpass(10, np.abs(a), 6.)
                    yield np.stack((v, self.second_bias + self.bias_tracking * (level - .65)))
                else:
                    yield v

        def clipped():
            for a, left, n in _context(voltage(), 1):
                bias = self.second_bias
                if self.bias_tracking:
                    a, bias = a
                wet = _integrated(second_gain * a + bias, 1.0) - np.tanh(bias)
                v = (wet + self.parallel * a)[..., left : left + n]
                v = v - filters.lowpass(5, v, self.output_hz)
                v = filters.shelf(6, v, self.low_hz, self.low_db)
                v = filters.shelf(7, v, self.mid_hz, self.mid_db)
                out = filters.lowpass(8, v, self.cutoff_hz)
                out = filters.rodent_filter(out, self.filter_position)
                if self.output_stage:
                    # The output rails are in internal voltage units, so
                    # changing playback trim cannot change the distortion.
                    # Keep the new nonlinearity inside the oversampled path.
                    rail = np.where(out > 0., 2.96, 2.33)
                    limited = out * db_to_gain(1.06) / (1. + (out/rail)**6)**(1./6.)
                    limited -= filters.lowpass(11, limited, 5.)
                    out += self.output_stage*(limited-out)
                yield gain * out

        out = np.empty_like(x, dtype=float)
        start = 0
        for y, left, n in _context(clipped(), 12 * factor):
            base = resample_poly(y, 1, factor, axis=-1)
            offset = left // factor
            out[..., start : start + n // factor] = base[..., offset : offset + n // factor]
            start += n // factor
        if self.dynamics:
            _restore_envelope(x, out, ctx.sr, self.dynamics)
        if self.low_relief:
            out = filt(out, "lowshelf", 390., ctx.sr, gain_db=16.*self.low_relief)
        if self.tail_dynamics:
            _restore_decay(dry_input, out, ctx.sr, self.tail_dynamics)
        return out


def _window_levels(x, lo, hi):
    power = np.square(x, dtype=float).reshape(-1, x.shape[-1]).mean(axis=0)
    total = np.r_[0., np.cumsum(power)]
    return 10.*np.log10(np.maximum(1.e-20, (total[hi]-total[lo])/(hi-lo)))


def _restore_decay(dry, wet, sr, amount):
    """Track local compression after each onset with a shared stereo gain."""
    length = dry.shape[-1]
    hop = max(1, round(.01*sr))
    centers = np.arange(0, length, hop)
    lo, hi = np.maximum(0, centers-3*hop), np.minimum(length, centers+3*hop)

    clean, driven = _window_levels(dry, lo, hi), _window_levels(wet, lo, hi)
    correction = np.zeros_like(clean)
    anchor = 0
    for j in range(1, len(centers)):
        # A quieter new pick must not inherit attenuation from a loud note.
        if clean[j] >= clean[anchor] or clean[j] > clean[max(0, j-5)]+2.5:
            anchor = j
        missing = (clean[anchor]-clean[j]) - (driven[anchor]-driven[j])
        target = min(12., max(0., missing), max(0., clean[anchor]-clean[j]))
        if clean[j] < -100.:
            target = correction[j-1]
        # Let re-attacks through faster than the falling envelope.
        rate = .65 if target < correction[j-1] else .16
        correction[j] = correction[j-1]+rate*(target-correction[j-1])
    wet *= np.exp(np.interp(np.arange(length), centers, correction)*(-amount*np.log(10.)/20.))


def _restore_envelope(dry, wet, sr, amount):
    """Reintroduce level differences lost to saturation, in place.

    Estimate the change in gain on overlapping sections. Ignore silence
    and limit correction so a pickup null cannot cause a large boost.
    """
    length = dry.shape[-1]
    hop = max(1, round(.008*sr))
    centers = np.arange(0, length, hop)
    lo = np.maximum(0, centers-3*hop)
    hi = np.minimum(length, centers+3*hop)

    a, b = _window_levels(dry, lo, hi), _window_levels(wet, lo, hi)
    active = (a > a.max()-32.) & (b > b.max()-32.)
    if not active.any():
        return
    ratio = a-b
    delta = np.clip(ratio-np.median(ratio[active]), -5., 3.)
    fade = np.clip((a-a.max()+48.)/16., 0., 1.)
    db = np.convolve(np.pad(delta*fade, 2, mode="edge"), [.08, .22, .40, .22, .08], mode="valid")
    wet *= np.exp(np.interp(np.arange(length), centers, db)*(amount*np.log(10.)/20.))
