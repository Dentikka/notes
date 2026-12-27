"""A parametric drive pedal with independent pre- and post-clipping filters."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter, resample_poly

from notes.engine.base import Effect, RenderContext
from notes.engine.dsp import db_to_gain
from notes.engine.registry import register_effect


def _pole(x, sr, hz):
    """First-order lowpass with a prewarped bilinear corner."""
    a = np.tan(np.pi*min(hz/sr, .45))
    b = a/(1.+a)
    return lfilter([b, b], [1., 2.*b-1.], x, axis=-1)


@register_effect('pedal_drive')
@dataclass(frozen=True, kw_only=True)
class PedalDrive(Effect):
    """An empirical overdrive or distortion stage for a direct guitar.

    The input is AC coupled. bass_db sets low-frequency gain below tight_hz
    relative to the midrange. bandwidth_hz limits the signal driving the
    nonlinear element. gain_db acts before clipping. compression interpolates
    from logarithmic soft saturation (0) to a limiting tanh (1). bias controls
    asymmetry. direct adds a parallel, unclipped AC-coupled signal.
    The presence shelf and output filter act on the resulting harmonics.
    trim_db determines the final output level without affecting distortion.

    All coefficients are scalar controls. No waveform or measured impulse is
    stored. Put a Cabinet after this effect when modelling a miked speaker.
    """
    gain_db: float = 32.
    tight_hz: float = 650.
    bass_db: float = -12.
    bandwidth_hz: float = 6000.
    compression: float = .85
    bias: float = .08
    direct: float = .15
    presence_hz: float = 2400.
    presence_db: float = -5.
    cutoff_hz: float = 6500.
    trim_db: float = -20.

    def __post_init__(self):
        for name, lo, hi in (
            ('gain_db', -24., 84.), ('tight_hz', 20., 6000.), ('bass_db', -42., 12.),
            ('bandwidth_hz', 200., 24000.), ('compression', 0., 1.), ('bias', -1., 1.),
            ('direct', 0., 12.), ('presence_hz', 50., 18000.), ('presence_db', -30., 18.),
            ('cutoff_hz', 150., 24000.), ('trim_db', -80., 24.)
        ):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                    or not lo <= value <= hi):
                raise ValueError(f'{name} must be finite and in [{lo}, {hi}]')
            object.__setattr__(self, name, float(value))

    def tail(self, ctx: RenderContext) -> float:
        return .12

    def _clip(self, x, factor=4):
        # Oversample only the nonlinear stage. Subtract the value at zero so
        # a biased pedal remains silent without any input.
        up = resample_poly(x, factor, 1, axis=-1)
        z = db_to_gain(self.gain_db)*up+self.bias
        hard = np.tanh(z)-np.tanh(self.bias)
        soft = np.arcsinh(z)-np.arcsinh(self.bias)
        wet = self.compression*hard+(1.-self.compression)*soft
        return resample_poly(wet, 1, factor, axis=-1)[..., :x.shape[-1]]

    def process(self, x: np.ndarray, ctx: RenderContext) -> np.ndarray:
        if not x.size:
            return x.copy()
        sr = ctx.sr
        direct = x-_pole(x, sr, 22.)
        pre = direct+(db_to_gain(self.bass_db)-1.)*_pole(direct, sr, self.tight_hz)
        wet = self._clip(_pole(pre, sr, self.bandwidth_hz))
        y = wet+self.direct*direct
        y -= _pole(y, sr, 28.)
        high = y-_pole(y, sr, self.presence_hz)
        y += (db_to_gain(self.presence_db)-1.)*high
        return db_to_gain(self.trim_db)*_pole(y, sr, self.cutoff_hz)
