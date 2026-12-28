"""One-way bridge coupling to freely vibrating piano strings.

This is a parallel modal response to the synthetic strings and their attacks.
No recording, measured impulse, or reference phase enters the signal path.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.signal import butter, lfilter, oaconvolve, sosfilt

from notes.engine.dsp import stable_seed


def validate_resonance(instrument):
    for name, lo, hi in (('sympathetic', 0., 2.), ('resonance_time', .25, 2.),
                         ('resonance_diffusion', 0., 1.)):
        x = getattr(instrument, name)
        if (isinstance(x, (bool, np.bool_)) or not isinstance(x, (float, int, np.floating, np.integer))
                or not lo <= x <= hi):
            raise ValueError(f'{name} must be finite in [{lo}, {hi}]')
        object.__setattr__(instrument, name, float(x))
    if not isinstance(instrument.resonance_only, bool) or (instrument.resonance_only and not instrument.sympathetic):
        raise ValueError('resonance_only is boolean and requires positive sympathetic gain')


def _spans(n, pedal, holds, undamped):
    """Intervals of constant lift. Overlapping held keys have priority."""
    if undamped:
        return [(0, n, 1.)]
    changes = defaultdict(int)
    for start, stop in holds:
        changes[start] += 1
        changes[stop] -= 1
    current, pressed = 0., 0
    result = []
    for at in sorted({0, *pedal, *changes}):
        if at >= n:
            break
        pressed += changes.get(at, 0)
        current = pedal.get(at, current)
        level = 1. if pressed else current
        if result and result[-1][2] == level:
            continue
        if result:
            result[-1] = (result[-1][0], at, result[-1][2])
        result.append((at, n, level))
    return result


def _ring(drive, impulse, spans, sr, hz, lifetime, damping):
    """Complex first-order resonator. Carry state through every damper step."""
    phase = np.exp(2j*np.pi*hz/sr)
    attenuation = np.log(1000.)/lifetime
    # The steady-state coupling stays bounded even at exact resonance.
    gain = -.18*np.expm1(-attenuation/sr)
    state = 0j
    y = np.zeros(len(drive))
    for start, stop, lift in spans:
        if not lift:
            if not state:
                continue
            # Closed dampers absorb prior energy. They cannot feed it back
            # when the pedal is pressed again.
            rate = attenuation+damping
            end = min(stop, start+int(np.ceil(40.*sr/rate)))
            angles = np.arange(1, end-start+1)*((2j*np.pi*hz-rate)/sr)
            tail = state*np.exp(angles)
            y[start:end] = tail.imag
            state = tail[-1] if end == stop else 0j
        else:
            pole = phase*np.exp(-(attenuation+(1.-lift)**2*damping)/sr)
            x = lift*(gain*drive[start:stop]+impulse[start:stop])
            ringing, _ = lfilter([1.], [1., -pole], x, zi=[pole*state])
            y[start:stop] = ringing.imag
            state = ringing[-1]
    return y


def _diffuse(sr, count, pedal, strokes, lifetime):
    """Unresolved modes of the lifted bank, excited by the same bridge taps.

    A common synthetic, band-limited decaying kernel gives different hammer
    contacts the same body colour. Integrate extra loss over the *intervening*
    pedal history so lifting again cannot restore previously dissipated energy.
    """
    out = np.zeros(count)
    if not any(pedal.values()):
        return out
    length = max(1, round(4.*sr*lifetime))
    t = np.arange(length)/sr
    rng = np.random.default_rng(stable_seed('piano diffuse field', sr))
    response = sosfilt(butter(2, (120., min(.32*sr, 1450.)), fs=sr, btype='bandpass', output='sos'),
                       rng.standard_normal(length))
    response *= 1./np.std(response)
    response *= -np.expm1(-t/.014)*np.exp(-2.2*t/lifetime)
    depth = np.zeros(count)
    for start, stop, lift in _spans(count, pedal, (), False):
        depth[start:stop] = lift
    loss = np.cumsum((1.-depth)**2)*(45./sr)
    for hits in strokes.values():
        for _, _, start, tap in hits:
            span = slice(start, start+len(tap))
            if not np.any(depth[span]):
                continue
            # The positive exponent spans only the 7 ms excitation.
            drive = tap*depth[span]*np.exp(loss[span]-loss[start])
            wet = oaconvolve(response, drive)
            end = min(count, start+len(wet))
            out[start:end] += wet[:end-start]*np.exp(loss[start]-loss[start:end])
    return out


class StringBank:
    """One resonator bank per track with the active key removed from its own drive."""

    def __init__(self, instrument, events, pedal, tempo, ctx, n, offset):
        self.instrument = instrument
        self.ctx = ctx
        self.n = n
        self.step = max(1, ctx.sr//13000)
        self.sr = ctx.sr/self.step
        self.count = (n+self.step-1)//self.step
        # Both rate changes use causal low-pass filters. A future attack
        # must never appear before the key or the pedal moves.
        self.filter = butter(8, .37*self.sr, fs=ctx.sr, output='sos')
        self.pedal = {}
        self.holds = defaultdict(list)

        def sample(t):
            position = ctx.samples(tempo.seconds(t))-offset
            return max(0, (position+self.step-1)//self.step)

        for t, lift in pedal:
            self.pedal[sample(t)] = lift
        for e in events:
            key = round(e.pitch)
            stop = self.count if e.param('undamped') or e.param('pedal') else sample(e.end)
            self.holds[key].append((sample(e.time), stop))
        self.force = np.zeros(self.count)
        self.pulses = np.zeros(self.count)
        self.strokes = defaultdict(list)

    def excite(self, start, key, samples, seed):
        """Add a filtered bridge drive and a short force at hammer contact.

        The action strength follows the first 12 ms of the synthetic strike.
        A broadband impulse begins only after that observation is available.
        """
        if not len(samples) or not np.any(samples):
            return
        i = (start+self.step-1)//self.step
        x = sosfilt(self.filter, samples)[i*self.step-start::self.step].copy()
        if not len(x):
            return
        self.force[i:i+len(x)] += x
        size = min(self.ctx.samples(.012), len(samples))
        level = np.sqrt(np.mean(samples[:size]**2))
        j = (start+size+self.step-1)//self.step
        width = min(max(4, round(.007*self.sr)), self.count-j)
        rng = np.random.default_rng(stable_seed('piano bridge', seed))
        tap = rng.standard_normal(width)*np.hanning(width)
        tap *= .008*level/max(np.linalg.norm(tap), 1.e-12)
        self.pulses[j:j+len(tap)] += tap
        self.strokes[key].append((i, x, j, tap))

    def render(self):
        y = np.zeros(self.count)
        if not self.strokes:
            return np.zeros(self.n)
        piano = self.instrument
        boundary = getattr(piano, 'undamped_from', None)
        for key in range(21, 109):
            if len(self.strokes) == 1 and key in self.strokes:
                continue
            spans = _spans(self.count, self.pedal, self.holds.get(key, ()),
                           boundary is not None and key >= boundary)
            if not any(depth for _, _, depth in spans):
                continue
            force, pulse = self.force, self.pulses
            if key in self.strokes:
                force, pulse = force.copy(), pulse.copy()
                for i, x, j, tap in self.strokes[key]:
                    force[i:i+len(x)] -= x
                    pulse[j:j+len(tap)] -= tap
            base = self.ctx.a4*2.**((key-69)/12.)
            if getattr(piano, 'stretch_tuning', 0.):
                from notes.engine.grand import tuning_ratio

                base *= tuning_ratio(key, piano.stretch_tuning)
            b = piano.string_response(key)[0] if hasattr(piano, 'string_response') else piano.stiffness
            damping = np.interp(key, [21, 48, 72, 108], [17., 36., 58., 68.])
            for h in range(1, 7):
                hz = base*h*np.sqrt((1.+b*h*h)/(1.+b))
                if hz >= .36*self.sr or hz >= 4600.:
                    break
                life = 7.5*(220./hz)**.25*piano.resonance_time
                weight = (1./np.sqrt(1.+(140./hz)**6))/(1.+(hz/780.)**1.25)
                response = _ring(force, pulse, spans, self.sr, hz, life, damping)
                y += weight*response/h**1.15
        if piano.resonance_diffusion:
            field = _diffuse(self.sr, self.count, self.pedal, self.strokes, piano.resonance_time)
            y += 8.*piano.resonance_diffusion*field
        up = np.zeros(self.n)
        up[::self.step] = self.step*y
        return piano.sympathetic*sosfilt(self.filter, up)
