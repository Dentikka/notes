"""Dynamic equalization driven by a second, silent synthesis of a track."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import gaussian_filter

from notes.engine.base import Effect, RenderContext
from notes.engine.registry import build_instrument, register_effect

if TYPE_CHECKING:
    from notes.engine.instruments.spectral_bank import SpectralBank


@register_effect('spectral_guide')
@dataclass(frozen=True, kw_only=True)
class SpectralGuide(Effect):
    """Match broad spectral balance after the normal amplifier and track inserts.

    The mixer plays the same score on a silent SpectralBank. Its normalized
    spectrum controls one bounded gain per time/frequency bin across channels.
    No guide samples or phases are mixed in. Use before delay and reverb.
    The centred analysis is offline and can smooth transients across a window.
    level_amount additionally follows relative dynamics (0 off, 1 full).
    This offline control measures both tracks' energies over the whole passage.
    """

    bank: SpectralBank | Mapping[str, Any] | None = None
    amount: float = .75
    level_amount: float = 0.
    limit_db: float = 12.

    def __post_init__(self):
        from notes.engine.instruments.spectral_bank import SpectralBank

        if isinstance(self.bank, Mapping):
            if self.bank.get('type') != 'spectral_bank':
                raise ValueError('guide needs a spectral_bank spec')
            object.__setattr__(self, 'bank', build_instrument(self.bank))
        if self.bank is not None and not isinstance(self.bank, SpectralBank):
            raise ValueError('guide needs a SpectralBank')
        for key, maximum in [('amount', 1.), ('level_amount', 1.), ('limit_db', 24.)]:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 <= value <= maximum:
                raise ValueError(f'{key} must be between 0 and {maximum}')

    def to_spec(self):
        return {**super().to_spec(), 'bank': self.bank.to_spec() if self.bank is not None else None}

    @property
    def active(self):
        return self.bank is not None and (self.amount > 0 or self.level_amount > 0) and self.limit_db > 0

    def process(self, x, ctx: RenderContext, *, guide=None):
        if not self.active:
            return x
        if guide is None or x.ndim != 2 or guide.ndim != 2 or guide.shape[1] != x.shape[1]:
            raise ValueError('SpectralGuide needs aligned channels-first source and guide')
        if x.shape[1] == 0:
            return x
        size = 2 ** round(np.log2(max(64, ctx.sr * .046)))
        hop = size // 4
        window = np.hanning(size+1)[:-1]
        # Sum of four shifted squared Hann windows equals 1.5.
        pad = size-hop

        def frames(audio):
            padded = np.pad(audio, ((0, 0), (pad, size)))
            return np.lib.stride_tricks.sliding_window_view(padded, size, axis=-1)[:, ::hop]

        def shape(z):
            power = np.mean(np.abs(z)**2, axis=0)
            smooth = gaussian_filter(power, sigma=(2., 55.*size/ctx.sr), truncate=3.)
            total = smooth.sum(axis=1, keepdims=True)
            return smooth / np.maximum(total, 1e-24), total

        source, target = frames(x), frames(guide)
        if self.level_amount:
            # One reference per track, shared across blocks. A constant change
            # of guide volume or additional silence must not shift the gain.
            def energy_db(audio):
                energy = np.einsum('ij,ij->', audio, audio, dtype=float) / len(audio)
                return 10*np.log10(max(energy, 1e-24))

            offset_db = energy_db(x) - energy_db(guide)
        out = np.zeros((x.shape[0], x.shape[1]+pad+size))
        # Six extra frames on either side cover the full temporal kernel.
        for start in range(0, source.shape[1], 192):
            end = min(start+192, source.shape[1])
            left = max(0, start-6)
            sl = slice(left, end+6)
            z = rfft(source[:, sl]*window)
            a, pa = shape(z)
            b, pb = shape(rfft(target[:, sl]*window))
            db = self.amount * (10*np.log10((b+1e-7)/(a+1e-7)))
            if self.level_amount:
                relative = 10*np.log10(np.maximum(pb, 1e-24)/np.maximum(pa, 1e-24)) + offset_db
                db += self.level_amount*relative
            db = np.where((pa > 1e-18) & (pb > 1e-18), db, 0.)
            gain = 10**(np.clip(db, -self.limit_db, self.limit_db)/20)
            use = slice(start-left, end-left)
            block = irfft(z[:, use]*gain[use])*window/1.5
            for i in range(end-start):
                offset = (start+i)*hop
                out[:, offset:offset+size] += block[:, i]
        return out[:, pad:pad+x.shape[1]]
