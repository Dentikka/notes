"""A parametric drive pedal with independent pre- and post-clipping filters."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter, resample_poly

from notes.engine.base import Effect, RenderContext
from notes.engine.dsp import db_to_gain
from notes.engine.registry import register_effect

# Calibrated to the isolated IDMT-GTR2 strokes in ToneTwist AFx,
# Harley Benton Rodent, Normal mode, volume 10. Only numeric parameters
# of this effect are estimated. See tools/rodent_audit.py.
_PARAMETERS = ('gain_db', 'tight_hz', 'bass_db', 'bandwidth_hz', 'bias', 'compression',
               'direct', 'presence_db', 'presence_hz', 'cutoff_hz', 'trim_db')
_SOFT = (45.0983059, 600.7049740, -6.3067563, 8036.4884824, -.2360969, 1., .7172016,
         -.3638276, 533.3433199, 5147.8642014, -17.9798659)
_HARD = (49.5400230, 2404.1843848, -4.5073865, 2403.9302220, -.95, 1., .0202511,
         -2.0013521, 1172.9598791, 6372.3661990, -16.9407291)
_BRIGHT = (4.8796768, 9000., 10689.4437824, -17.4867509)
_DARK = (-14.6644909, 564.5282402, 5338.0448756, -17.8454070)

# Separate measured switch positions with both knobs at their centers.
# Each tuple is a complete static operating point in _PARAMETERS order.
_SWITCH = {
    'turbo': (45.95078955, 294.26373545, -2.12806123, 11644.97154959, -.82236869,
              .97264175, 0., -2.28591287, 67.06306413, 4200.83709994, -6.67546812),
    'solo': (49.5668692, 2430.33534494, -7.58441136, 2431.33944554, -.95,
             1., .10711939, -3.03977965, 1947.31548506, 8371.01845796, -12.17586771),
}


def _position(name, value, minimum):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
            or not minimum <= value <= 1.):
        raise ValueError(f'{name} must be finite in [{minimum}, 1]')
    return float(value)


def _drive_point(distortion):
    w = np.log(distortion/.3)/np.log(1./.3)
    result = {}
    for key, a, b in zip(_PARAMETERS, _SOFT, _HARD, strict=True):
        result[key] = float(a*(b/a)**w if key.endswith('_hz') else a+w*(b-a))
    return result


def _pole(x, sr, hz):
    """First-order lowpass with a prewarped bilinear corner."""
    a = np.tan(np.pi*min(hz/sr, .45))
    b = a/(1.+a)
    return lfilter([b, b], [1., 2.*b-1.], x, axis=-1)


def _curve(z, mix):
    return mix*np.tanh(z)+(1.-mix)*np.arcsinh(z)


def _primitive(z, mix):
    """Antiderivative, up to a constant. Avoid cosh overflow at high gain."""
    a = np.abs(z)
    return mix*(a+np.log1p(np.exp(-2.*a)))+(1.-mix)*(z*np.arcsinh(z)-np.hypot(z, 1.))


def _integrated(z, mix):
    """Average clipping over each centred sample cell, with linear voltage.

    Split the interval at its centre so a reversal of slope within the
    cell is retained. The two half cells share antiderivative evaluations.
    Bound scratch memory independently of the length of the guitar track.
    """
    if z.shape[-1] < 2:
        return _curve(z, mix)
    out = np.zeros_like(z)
    out[..., 0] = .5*_curve(z[..., 0], mix)
    out[..., -1] = .5*_curve(z[..., -1], mix)
    for i in range(0, z.shape[-1]-1, 65536):
        j = min(z.shape[-1]-1, i+65536)
        edge = z[..., i:j+1]
        midpoint = .5*(edge[..., 1:]+edge[..., :-1])
        delta = .5*(edge[..., 1:]-edge[..., :-1])
        small = abs(delta) < 1e-5*(1.+abs(midpoint))
        denom = np.where(small, 1., delta)
        p = _primitive(edge, mix)
        q = _primitive(midpoint, mix)
        left = (q-p[..., :-1])/denom
        right = (p[..., 1:]-q)/denom
        if np.any(small):
            left[small] = _curve(midpoint[small]-.5*delta[small], mix)
            right[small] = _curve(midpoint[small]+.5*delta[small], mix)
        out[..., i:j] += .5*left
        out[..., i+1:j+1] += .5*right
    return out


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
    input_db adjusts the signal entering both paths. trim_db determines
    the final output level without affecting distortion.
    With integrated=True the nonlinear stage averages across each sample
    interval at the oversampled rate to reduce foldback at large gains.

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
    integrated: bool = False
    input_db: float = 0.

    def to_spec(self):
        spec = super().to_spec()
        if not self.input_db:
            spec.pop('input_db')
        return spec

    @classmethod
    def rodent(cls, distortion: float = .5, filter_position: float = .5, *,
               mode: str = 'normal', **overrides) -> PedalDrive:
        """Distortion calibrated on paired physical pedal notes.

        In normal mode, drive .3 to 1 changes input gain, pre-emphasis, bandwidth
        and clipping asymmetry together. The filter (0 bright to 1 dark)
        adjusts the output stage. At distortion .5 the two filter limits
        are calibrated. Other combinations interpolate or apply the same
        relative filter change. The two controls describe an empirical
        response at fixed pedal volume, not exact potentiometer tapers.
        Render after summing the pickup. As with preset(), keep input
        levels consistent when comparing voicings. The IR stores the
        resolved numeric settings and requires no reference files.
        Turbo and solo are single measured settings at (.5, .5).
        They have different output levels. Use trim_db for level matching.
        """
        drive = _position('distortion', distortion, .3)
        tone = _position('filter_position', filter_position, 0.)
        if not isinstance(mode, str) or mode not in ('normal', 'turbo', 'solo'):
            raise ValueError('mode must be normal, turbo or solo')
        if mode != 'normal':
            if drive != .5 or tone != .5:
                raise ValueError('turbo and solo require distortion=.5 and filter_position=.5')
            params = dict(zip(_PARAMETERS, _SWITCH[mode], strict=True))
            return cls(**{**params, 'integrated': True, **overrides})
        params = _drive_point(drive)
        mid = _drive_point(.5)
        endpoint = _BRIGHT if tone <= .5 else _DARK
        mix = abs(2.*tone-1.)
        for key, value in zip(_PARAMETERS[-4:], endpoint, strict=True):
            if key.endswith('_hz'):
                # On the bright side the shelf changes sign and its
                # corner moves by more than three octaves. Moving it
                # early avoids a boost around 3 kHz partway through.
                weight = 1.-(1.-mix)**3 if key == 'presence_hz' and tone < .5 else mix
                params[key] *= (value/mid[key])**weight
            else:
                params[key] += (value-mid[key])*mix
        return cls(**{**params, 'integrated': True, **overrides})

    @classmethod
    def preset(cls, name: str, **overrides) -> PedalDrive:
        """Scalar voicings fitted to isolated EGFxSet strokes (CC BY 4.0).

        These reproduce the response at one recorded setting per device.
        The files have individual gain normalization. gain_db therefore
        describes model drive and trim_db matches the stock guitar's mix
        level, not an absolute voltage or a manufacturer knob position.
        """
        if name == 'overdrive':
            options = dict(gain_db=58.9477, tight_hz=801.8, bass_db=-36., bandwidth_hz=6872.4,
                           compression=.7434, bias=-.1077, direct=9.385, presence_hz=100.,
                           presence_db=-3.5331, cutoff_hz=1106.94, trim_db=-24.5214)
        elif name == 'crunch':
            options = dict(gain_db=59.4163, tight_hz=270.51, bass_db=-4.5332, bandwidth_hz=7966.8,
                           compression=.9913, bias=.3783, direct=.2209, presence_hz=597.63,
                           presence_db=-6.3764, cutoff_hz=15836.17, trim_db=-18.8616)
        elif name == 'distortion':
            options = dict(gain_db=74.4113, tight_hz=586.4, bass_db=-10.9291, bandwidth_hz=6123.38,
                           compression=1., bias=.5905, direct=1.0825, presence_hz=135.,
                           presence_db=-6.0664, cutoff_hz=3020.92, trim_db=-16.0716)
        else:
            raise ValueError('unknown pedal preset, use overdrive, crunch or distortion')
        return cls(**{**options, 'integrated': True, **overrides})

    def __post_init__(self):
        if not isinstance(self.integrated, bool):
            raise ValueError('integrated must be boolean')
        for name, lo, hi in (
            ('gain_db', -24., 84.), ('tight_hz', 20., 6000.), ('bass_db', -42., 12.),
            ('bandwidth_hz', 200., 24000.), ('compression', 0., 1.), ('bias', -1., 1.),
            ('direct', 0., 12.), ('presence_hz', 50., 18000.), ('presence_db', -30., 18.),
            ('cutoff_hz', 150., 24000.), ('trim_db', -80., 24.), ('input_db', -60., 24.)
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
        if self.integrated:
            wet = _integrated(z, self.compression)-_curve(self.bias, self.compression)
        else:
            hard = np.tanh(z)-np.tanh(self.bias)
            soft = np.arcsinh(z)-np.arcsinh(self.bias)
            wet = self.compression*hard+(1.-self.compression)*soft
        return resample_poly(wet, 1, factor, axis=-1)[..., :x.shape[-1]]

    def process(self, x: np.ndarray, ctx: RenderContext) -> np.ndarray:
        return self._process(x, ctx, factor=4)

    def _process(self, x: np.ndarray, ctx: RenderContext, *, factor: int) -> np.ndarray:
        """Same path at alternate clip rates for convergence checks."""
        if not x.size:
            return x.copy()
        sr = ctx.sr
        if self.input_db:
            x = x*db_to_gain(self.input_db)
        direct = x-_pole(x, sr, 22.)
        pre = direct+(db_to_gain(self.bass_db)-1.)*_pole(direct, sr, self.tight_hz)
        wet = self._clip(_pole(pre, sr, self.bandwidth_hz), factor)
        y = wet+self.direct*direct
        y -= _pole(y, sr, 28.)
        high = y-_pole(y, sr, self.presence_hz)
        y += (db_to_gain(self.presence_db)-1.)*high
        return db_to_gain(self.trim_db)*_pole(y, sr, self.cutoff_hz)
