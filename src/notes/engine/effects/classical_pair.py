"""Mid-preserving stereo radiation from a classical guitar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from notes.engine.base import Effect, RenderContext
from notes.engine.dsp import filt
from notes.engine.registry import register_effect

# Band center in Hz and three signed contributions to the side channel.
# Fit to stereo power ratios, without importing recorded phases or IRs.
BANDS = (
    (95, 0.015277, 0.001180, -0.082454),
    (145, 0.022374, -0.014922, 0.036132),
    (185, -0.048846, -0.038397, -0.123397),
    (219, -0.084743, 0.009633, 0.105314),
    (272, -0.049943, -0.065991, -0.220464),
    (335, 0.012399, -0.058429, 0.270969),
    (410, 0.148310, -0.007711, -0.173506),
    (510, 0.122555, 0.008998, 0.092548),
    (640, -0.084126, 0.044155, 0.119353),
    (810, -0.227471, 0.203476, -0.226147),
    (1030, -0.012179, -0.163339, -0.035365),
    (1450, 0.030223, -0.067318, 0.121203),
    (2080, 0.109976, 0.095342, 0.143313),
    (2900, 0.125229, -0.018342, -0.033280),
    (4100, 0.115704, -0.087755, -0.012283),
    (5900, 0.037812, -0.006394, 0.053423),
    (8500, 0.038631, 0.036000, 0.141712),
)


@register_effect("classical_pair")
@dataclass(frozen=True, kw_only=True)
class ClassicalPair(Effect):
    """Turn a mono guitar into a centered pair with a variable difference signal.

    Both channels sum to the original center under constant-power downmix.
    For an existing two-channel source preserve the original side channel.
    """

    width: float = 1.0

    def __post_init__(self):
        if (
            isinstance(self.width, (bool, np.bool_))
            or not isinstance(self.width, (float, int, np.floating, np.integer))
            or not 0.0 <= self.width <= 1.5
        ):
            raise ValueError("width must be finite and in [0,1.5]")
        object.__setattr__(self, "width", float(self.width))

    def tail(self, ctx: RenderContext) -> float:
        return 0.075 if self.width else 0.0

    def process(self, x: np.ndarray, ctx: RenderContext) -> np.ndarray:
        a = np.atleast_2d(x)
        if a.ndim != 2 or len(a) not in (1, 2):
            raise ValueError("classical_pair expects one or two channels")
        mid = a[0] * np.sqrt(0.5) if len(a) == 1 else 0.5 * (a[0] + a[1])
        side = np.zeros_like(mid, dtype=float)
        if self.width and len(mid):
            lags = (0, ctx.samples(0.0027), ctx.samples(0.0065))
            for hz, *gains in BANDS:
                if hz > 0.44 * ctx.sr:
                    continue
                z = filt(mid, "bandpass", hz, ctx.sr, 1.8 if hz < 1300 else 1.15)
                for delay, weight in zip(lags, gains, strict=True):
                    if delay < len(z):
                        side[delay:] += weight * z[: len(z) - delay]
        side *= self.width
        if len(a) == 2:
            side += 0.5 * (a[0] - a[1])
        return np.stack((mid + side, mid - side))
