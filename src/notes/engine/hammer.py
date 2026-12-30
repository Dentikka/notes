"""Procedural nonlinear felt contact coupled to damped string modes.

A simplified lumped hammer and modal string, not a calibrated concert-piano model.
Contact is integrated at >=176.4 kHz; free ringing uses analytic damped modes.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

from notes.engine.articulation import _partial_gain_points, _unison_strings
from notes.engine.grand import modes as grand_modes
from notes.engine.grand import prompt, unison_response


def _radiation_loss_scale(value: object) -> float:
    try:
        scale = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError('radiation_loss_scale must be finite and in [0,4]') from error
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(scale) or not 0 <= scale <= 4:
        raise ValueError('radiation_loss_scale must be finite and in [0,4]')
    return scale


def _upper_controls(db, loss):
    for name, value, low, high in [('upper_db', db, -18., 18.), ('upper_loss', loss, 0., 4.)]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f'{name} must be finite and in [{low}, {high}]')


def _upper_weight(frequencies, k):
    """Smooth transition in absolute Hz, retaining the fundamental."""
    t = np.clip((frequencies-2800.)/1400., 0., 1.)
    return np.where(k > 1, t*t*(3.-2.*t), 0.)


def _block_mode(n, sr, start, frequency, state, decay):
    """Evaluate the same damped exponential on a product grid.

    Compute phase and decay at the start of each block and the 256 offsets
    once per mode. Re-anchoring phase every block bounds accumulated error
    without changing the oscillator or truncating the tail.
    """
    size = 256
    exponent = 1j*frequency-np.log(1000.)/decay
    origins = state*np.exp(exponent*(start+np.arange(0, n, size)/sr))
    offsets = np.exp(exponent*(np.arange(size)/sr))
    return (origins[:, None]*offsets[None, :]).real.reshape(-1)[:n]


def _damp(readout, number, first, damping):
    """Apply the contact history at absolute sample indices in the voice."""
    gate, low, high = damping
    curve = low if number == 1 else high
    i, j = max(0, gate-first), max(0, first-gate)
    n = min(len(readout)-i, len(curve)-j)
    if n > 0:
        readout[i:i+n] *= curve[j:j+n]


def _block_ring(output, sr, start, release, modes, detune, strings, controls, prompt_loss=None, sustain=8.,
                damping=None, first=0, partners=None):
    """Accumulate free, damped unisons after the unchanged contact head."""
    n = len(output)
    if not n:
        return
    times = start+np.arange(n)/sr
    onset = np.exp(-times/.06)
    blend = (1.-onset)*(.23 if strings is None else 1.)
    absolute = release+times
    accent = np.exp(-absolute/.06)
    offsets = np.linspace(-detune, detune, strings) if strings and strings > 1 else ()
    for number, w, qi, vi, b, decay, lift in modes:
        state = complex(vi, w*qi)
        main = _block_mode(n, sr, start, w, state, decay)
        if partners is not None:
            share, ratio = (p[number-1] for p in partners)
            partner = _block_mode(n, sr, start, w*ratio, state, decay)
            main += share * (1.-onset) * (partner-main)
        elif strings is None:
            partner = _block_mode(n, sr, start, w*2**(detune/1200.), state, decay)
            main = main*(1.-blend)+partner*blend
        elif strings > 1:
            total = np.zeros(n)
            for cents in offsets:
                if cents == 0:
                    total += main
                else:
                    unison_w = w*2**(cents/1200.)
                    total += _block_mode(n, sr, start, unison_w, complex(vi, unison_w*qi), decay)
            main = main*(1.-blend)+total*blend/strings
        readout = b*(1.+lift*accent)
        if prompt_loss is not None:
            readout *= prompt(times, prompt_loss[number-1], sustain)
        if controls is not None and number < controls.shape[1]:
            readout *= np.interp(absolute, controls[:, 0], controls[:, number])
        if damping is not None:
            _damp(readout, number, first, damping)
        output += readout*main


def _felt_force(before, free, compliance, felt, exponent):
    """Mean contact force from the change in felt potential over one step.

    The unknown compression at the end of the step is free - compliance*force.
    The secant of the unilateral felt potential balances the work exchanged
    with a moving string, even when contact begins or ends inside this step.
    """
    a = max(before, 0.)
    if a == 0. and free <= 0.:
        return 0.
    order = exponent+1.
    base = a**order
    force = felt*a**exponent
    for _ in range(6):
        end = free-compliance*force
        step = end-before
        if abs(step) < 1.e-10:
            return felt*max(0., .5*(end+before))**exponent
        b = max(0., end)
        mean = (felt/order)*(b**order-base)/step
        slope = (felt*b**exponent-mean)/step
        correction = (force-mean)/(1.+compliance*max(0., slope))
        force = max(0., force-correction)
        if abs(correction) < 1.e-10:
            break
    return force


def struck_string(freq: float, n: int, sr: int, velocity: float, *,
                  brightness: float = 0.65, stiffness: float = 0.00012,
                  sustain: float = 8.0, detune: float = 1.4, radiation: bool = False,
                  attack_presence: float = 0.0, hammer_mass_scale: float = 1.0,
                  partial_gain_points: tuple[tuple[float, ...], ...] = (),
                  unison_strings: int | None = None, hammer_speed: float | None = None,
                  felt_stiffness_scale: float = 1.0, contact_oversample: int = 1,
                  radiation_compensation: float = 0.0,
                  radiation_loss_scale: float = 1.0,
                  upper_db: float = 0., upper_loss: float = 1.,
                  ring_method: str = 'direct',
                  grand_key: float | None = None,
                  balanced: bool = False,
                  unison_motion: float = 0.,
                  touch_voicing: float = 0.,
                  felt_colour: float = 0.,
                  colour_db: tuple = (),
                  fundamental_db: float = 0.,
                  _treble_pair: tuple[float, float] | None = None,
                  _damping: tuple[int, np.ndarray, np.ndarray] | None = None,
                  _strike=None,
                  _modal_state: dict | None = None,
                  _audit: dict[str, float] | None = None) -> np.ndarray:
    """Return bridge-velocity-like output following one felt hammer impact.

    Frequencies and stiffness define the modes, velocity the initial hammer speed.
    The contact has a compression-only power-law force; no prerecorded excitation.
    hammer_mass_scale changes the physical impact, not an output equalizer.
    partial_gain_points changes only modal readout, including both unison
    components and the integrated contact head. Empty preserves the old output.
    unison_strings optionally uses 1..3 equally weighted free-ring components
    from the same impact state. None keeps the original unequal pair. This
    readout approximation does not simulate separate coupled contact states.
    hammer_speed optionally sets initial hammer speed in model m/s, from 0 to 4.
    None retains 0.6 + 3.4*velocity; velocity zero remains a silent note-off.
    felt_stiffness_scale multiplies the compression-force coefficient. Optional
    contact_oversample refines only integration, keeping the output mode band.
    radiation_compensation restores a fraction of synthetic modal readout power
    removed by the register tap: one scalar from the impact state, not a body
    model, recorded response, change of modal ratios or altered contact force.
    radiation_loss_scale independently multiplies the extra register-dependent
    positive damping, during both contact and free ringing. Zero removes only
    that extra loss, preserving intrinsic sustain losses and the radiation tap;
    one retains the accepted behavior. This is not a soundboard identification.
    upper_db and upper_loss affect modes above 2.8 kHz, fully from 4.2 kHz,
    excluding the fundamental. Gain affects the modal readout only. Loss
    multiplies the extra damping, never the intrinsic decay of the string.
    grand_key enables the register-dependent readout and two-stage decay.
    Contact is still integrated with the original mechanical damping.
    """
    if ring_method not in ('direct', 'blocks'):
        raise ValueError('ring_method must be direct or blocks')
    if not np.isfinite(hammer_mass_scale) or not 0.25 <= hammer_mass_scale <= 4:
        raise ValueError("hammer_mass_scale must be between 0.25 and 4")
    if not np.isfinite(felt_stiffness_scale) or not .25 <= felt_stiffness_scale <= 16:
        raise ValueError('felt_stiffness_scale must be between .25 and 16')
    if (isinstance(contact_oversample, bool) or not isinstance(contact_oversample, int)
            or not 1 <= contact_oversample <= 16):
        raise ValueError('contact_oversample must be an integer from 1 to 16')
    if not np.isfinite(radiation_compensation) or not 0 <= radiation_compensation <= 1:
        raise ValueError('radiation_compensation must be between 0 and 1')
    if radiation_compensation and not radiation:
        raise ValueError('radiation_compensation requires radiation=True')
    radiation_loss_scale = _radiation_loss_scale(radiation_loss_scale)
    _upper_controls(upper_db, upper_loss)
    if not radiation and (upper_db or upper_loss != 1.):
        raise ValueError('upper controls require radiation=True')
    if radiation_loss_scale != 1 and not radiation:
        raise ValueError('radiation_loss_scale requires radiation=True')
    if hammer_speed is not None:
        try:
            hammer_speed = float(hammer_speed)
        except (TypeError, ValueError) as error:
            raise ValueError('hammer_speed must be finite and between 0 and 4') from error
        if not np.isfinite(hammer_speed) or not 0 <= hammer_speed <= 4:
            raise ValueError('hammer_speed must be finite and between 0 and 4')
    points = _partial_gain_points(partial_gain_points)
    controls = np.asarray(points) if points else None
    strings = _unison_strings(unison_strings)
    if (isinstance(unison_motion, bool) or not isinstance(unison_motion, (int, float))
            or not 0 <= unison_motion <= 1 or (unison_motion and grand_key is None)):
        raise ValueError('unison_motion needs a grand key and a finite value in [0,1]')
    if (isinstance(touch_voicing, bool) or not isinstance(touch_voicing, (int, float))
            or not 0 <= touch_voicing <= 1 or (touch_voicing and grand_key is None)):
        raise ValueError('touch_voicing needs a grand key and a finite value in [0,1]')
    if (isinstance(felt_colour, bool) or not isinstance(felt_colour, (int, float))
            or not 0 <= felt_colour <= 1 or (felt_colour and grand_key is None)):
        raise ValueError('felt_colour needs a grand key and a finite value in [0,1]')
    if (isinstance(fundamental_db, bool) or not isinstance(fundamental_db, (int, float))
            or not -10 <= fundamental_db <= 10 or (fundamental_db and grand_key is None)):
        raise ValueError('fundamental_db needs a grand key and a finite value in [-10,10]')
    if colour_db and (grand_key is None or len(colour_db) != 3 or
                      any(isinstance(v, bool) or not isinstance(v, (int, float)) or not -10 <= v <= 10
                          for v in colour_db)):
        raise ValueError('colour_db needs a grand key and three finite offsets in [-10,10]')
    if strings is not None and (not np.isfinite(detune) or detune < 0):
        raise ValueError('explicit unison detune must be finite and nonnegative')
    if n <= 0:
        return np.zeros(0)
    if velocity <= 0:
        return np.zeros(n)
    factor = max(1, int(np.ceil(176400 / sr)))*contact_oversample
    rate = sr * factor
    dt = 1 / rate
    k = np.arange(1, min(65, int(0.40 * sr / freq) + 1), dtype=float)
    if not len(k):
        return np.zeros(n)
    frequencies = freq * k * np.sqrt((1 + stiffness * k * k) / (1 + stiffness))
    keep = frequencies < 0.4 * sr
    k, frequencies = k[keep], frequencies[keep]
    if (strings is not None and strings > 1 and len(frequencies)
            and detune >= 1200*np.log2(.45*sr/max(frequencies))):
        raise ValueError('explicit unison frequencies must remain below .45 of the sample rate')
    omega = 2 * np.pi * frequencies
    partners = None
    if unison_motion and strings is None:
        partners = unison_response(grand_key, k, detune, unison_motion)
    if _treble_pair is not None and strings is None and len(k):
        cents, share = _treble_pair
        partners = (np.full(len(k), .23), np.full(len(k), 2.**(detune/1200.)))
        partners[0][0] = share
        partners[1][0] = 2.**(cents/1200.)
    if partners is not None and (not np.all(np.isfinite(partners[1]))
                                 or np.any(frequencies*partners[1] >= .45*sr)):
        raise ValueError('unison frequencies must remain below .45 of the sample rate')
    coupling = np.sin(np.pi * k * 0.135)
    bridge = np.sin(np.pi * k * 0.965)
    # The old near-bridge velocity tap boosts overtones relative to the fundamental.
    # Blend a displacement-like modal readout above A2; A2 and below remain identical.
    register = float(np.clip(np.log2(freq / 110) / 2.6, 0, 1)) if radiation else 0.0
    bridge *= k ** (-1.2 * register)
    if upper_db or upper_loss != 1.:
        upper_weight = _upper_weight(frequencies, k)
    # Keep compensation referenced to the original tap so it cannot
    # undo an intentional change in the upper partials' readout gain.
    unshaped = bridge
    if upper_db:
        bridge = bridge*10**(upper_weight*upper_db/20.)
    # A bounded onset-only lift; the accepted long-term spectral balance is unchanged.
    upper = float(np.clip(np.log2(freq / 261.625565) / 1.333333, 0, 1))
    onset_lift = 0.4 * attack_presence * upper * (1 - 1 / k)
    mass = 0.012 * (220 / freq) ** 0.35
    hammer_mass = 0.007 * (220 / freq) ** 0.15
    hammer_mass *= hammer_mass_scale
    # Force constant has units for the chosen power law; hardness sets felt stiffness.
    felt = 2.0e9 * (0.45 + brightness)
    felt *= felt_stiffness_scale
    exponent = 2.3
    hammer_x, hammer_v = 0.0, 0.6 + 3.4 * velocity if hammer_speed is None else hammer_speed
    initial_hammer_speed = hammer_v
    q, speed = np.zeros(len(k)), np.zeros(len(k))
    c, s = np.cos(omega * dt), np.sin(omega * dt)
    t60 = sustain * (220 / freq) ** 0.28 / (1 + 0.045 * (k - 1) ** 1.2)
    # Frequency-dependent loss is additional to the original per-mode decay.
    extra = radiation_loss_scale * register * (frequencies / 1400) ** 1.2
    if upper_loss != 1.:
        extra *= 1.+(upper_loss-1.)*upper_weight
    t60 /= 1 + extra
    damping = np.exp(-np.log(1000) * dt / t60)
    prompt_loss = None
    if grand_key is not None:
        if not radiation or not np.isfinite(grand_key):
            raise ValueError('grand_key requires radiation and a finite key')
        scale, t60, prompt_loss = grand_modes(grand_key, velocity, k, frequencies, t60, sustain,
                                             balanced=balanced, touch_voicing=touch_voicing,
                                             fundamental_db=fundamental_db)
        bridge = bridge*scale
        if felt_colour and grand_key < 75:
            from notes.engine.grand import felt_colour_gain

            bridge *= felt_colour_gain(grand_key, velocity, k, frequencies, felt_colour)
        if colour_db:
            db = np.interp(frequencies, (700., 1400., 2800., 5600., 9000.), (0., *colour_db, 0.))
            bridge *= 10.**(db*(k > 1)/20.)
    contact_samples = min(n * factor, int(0.025 * rate))
    contact = np.zeros(contact_samples)
    contact_gains = None
    if controls is not None:
        contact_gains = np.ones((contact_samples, len(k)))
        contact_time = np.arange(contact_samples)/rate
        for index, number in enumerate(k.astype(int)):
            if number < controls.shape[1]:
                contact_gains[:, index] = np.interp(contact_time, controls[:, 0], controls[:, number])
    touched = False
    stop = contact_samples
    incident = None if _strike is None or hammer_v == 0 else _strike.incident(omega)
    if incident is not None:
        old_speed, old_q = incident
        # Set the contact origin at the instantaneous deflection of the key.
        # Continue its free motion during the collision. Only the additional
        # forced motion goes to the output, since older voices already ring.
        hammer_x = float(coupling @ old_q)
        compliance = .5*dt*dt/hammer_mass+float(coupling**2 @ ((1.-c)/omega**2))/mass
        if _audit is not None:
            _audit['incoming_energy'] = .5*mass*float(np.sum(old_speed**2+(omega*old_q)**2))
    for i in range(contact_samples):
        if incident is None:
            compression = max(0.0, hammer_x - float(coupling @ q))
            force = felt * compression ** exponent
        else:
            compression = hammer_x - float(coupling @ (q+old_q))
            free = hammer_x + dt*hammer_v - float(coupling @ (c*(q+old_q)+s*(speed+old_speed)/omega))
            force = _felt_force(compression, free, compliance, felt, exponent)
            old_q, old_speed = ((c*old_q+s*old_speed/omega)*damping,
                                (c*old_speed-omega*s*old_q)*damping)
        acceleration = coupling * force / mass
        new_q = c * q + s * speed / omega + (1 - c) * acceleration / omega ** 2
        speed = (c * speed - omega * s * q + s * acceleration / omega) * damping
        q = new_q * damping
        hammer_v -= dt * force / hammer_mass
        hammer_x += dt * hammer_v
        if incident is not None:
            hammer_x += .5*dt*dt*force/hammer_mass
            compression = hammer_x-float(coupling @ (q+old_q))
        readout = bridge * (1 + onset_lift * np.exp(-i * dt / 0.06))
        if contact_gains is not None:
            readout = readout*contact_gains[i]
        contact[i] = readout @ speed
        touched |= force > 0.001
        if touched and compression <= 0:
            stop = i + 1
            break
    if _strike is not None and touched:
        length = n if _damping is None else _damping[0]+len(_damping[1])
        _strike.transfer(omega, q, speed, t60, sr, length, stop/rate, detune, strings,
                         _damping, prompt_loss, sustain, partners)
    if incident is not None and _audit is not None:
        _audit['combined_energy'] = .5*mass*float(np.sum((speed+old_speed)**2+(omega*(q+old_q))**2))
    # Decimate only the integrated contact. Pad with free ringing to avoid an edge transient.
    compensation = 1.
    if (radiation_compensation or _audit is not None) and register:
        state_power = speed*speed+(omega*q)**2
        original_power = float(np.sum(np.sin(np.pi*k*.965)**2*state_power))
        filtered_power = float(np.sum(unshaped*unshaped*state_power))
        if filtered_power > np.finfo(float).tiny:
            unit_compensation = np.sqrt(original_power/filtered_power)
            compensation = unit_compensation**radiation_compensation
        else:
            unit_compensation = 1.
    else:
        unit_compensation = 1.
    if _audit is not None:
        # Diagnostic bookkeeping only, never used to alter the force or state.
        # A decrease of total energy includes both modeled damping and numerical
        # error; this does not identify all missing energy as physical loss.
        _audit.update(contact_seconds=stop/rate, initial_energy=.5*hammer_mass*initial_hammer_speed**2,
            string_energy=.5*mass*float(np.sum(speed*speed+(omega*q)**2)),
            hammer_energy=.5*hammer_mass*hammer_v**2, readout_power_gain=float(unit_compensation),
            separated=float(touched and compression <= 0))
    if _modal_state is not None:
        # Numerical diagnostics for calibrating decay and radiation.
        # No phases or audio need to be persisted.
        _modal_state.update(frequencies=frequencies.copy(), t60=t60.copy(),
                            amplitude=.11*abs(bridge)*np.hypot(speed, omega*q))
    contact = contact[:stop]
    total = n * factor
    end = min(total, stop + 64 * factor)
    times = np.arange(max(0, end - stop)) / rate
    extension = np.zeros(len(times))
    for number, w, qi, vi, b, decay, lift in zip(k.astype(int), omega, q, speed, bridge, t60, onset_lift, strict=True):
        readout = b * (1 + lift * np.exp(-(stop / rate + times) / 0.06))
        if prompt_loss is not None:
            readout *= prompt(times, prompt_loss[number-1], sustain)
        if controls is not None and number < controls.shape[1]:
            readout *= np.interp(stop/rate+times, controls[:, 0], controls[:, number])
        extension += readout * (vi * np.cos(w * times) - w * qi * np.sin(w * times)) * np.exp(-np.log(1000)*times/decay)
    head = resample_poly(np.concatenate((contact, extension)), 1, factor)
    # The rest of the ring is evaluated at the output rate, at the same physical times.
    y = np.zeros(n)
    count = min(n, int(np.ceil(stop / factor)) + 16)
    y[:count] = head[:count]
    if ring_method == 'blocks':
        modes = zip(k.astype(int), omega, q, speed, bridge, t60, onset_lift, strict=True)
        _block_ring(y[count:], sr, count/sr-stop/rate, stop/rate, modes, detune, strings, controls,
                    prompt_loss, sustain, _damping, count, partners)
        output = y*.11
        return output*compensation if compensation != 1. else output
    times = np.arange(count, n) / sr - stop / rate
    for number, w, qi, vi, b, decay, lift in zip(k.astype(int), omega, q, speed, bridge, t60, onset_lift, strict=True):
        phase = w * times
        primary = vi * np.cos(phase) - w * qi * np.sin(phase)
        if partners is not None:
            share, ratio = (p[number-1] for p in partners)
            partner_phase = w * ratio * times
            partner = vi * np.cos(partner_phase) - w * qi * np.sin(partner_phase)
            ringing = primary + share * (1.-np.exp(-times/.06)) * (partner-primary)
        elif strings is None:
            partner_phase = w * 2 ** (detune / 1200) * times
            partner = vi * np.cos(partner_phase) - w * qi * np.sin(partner_phase)
            # Preserve the original unequal secondary polarization exactly.
            blend = 0.23 * (1 - np.exp(-times / 0.06))
            ringing = (1 - blend) * primary + blend * partner
        elif strings == 1:
            ringing = primary
        else:
            combined = np.zeros_like(primary)
            for cents in np.linspace(-detune, detune, strings):
                if cents == 0:
                    combined += primary
                else:
                    unison_w = w*2**(cents/1200)
                    combined += vi*np.cos(unison_w*times)-unison_w*qi*np.sin(unison_w*times)
            blend = 1-np.exp(-times/.06)
            ringing = (1-blend)*primary+blend*combined/strings
        readout = b * (1 + lift * np.exp(-(stop / rate + times) / 0.06))
        if prompt_loss is not None:
            readout *= prompt(times, prompt_loss[number-1], sustain)
        if controls is not None and number < controls.shape[1]:
            readout *= np.interp(stop/rate+times, controls[:, 0], controls[:, number])
        if _damping is not None:
            _damp(readout, number, count, _damping)
        y[count:] += readout * ringing * np.exp(-np.log(1000)*times/decay)
    output = y*0.11
    return output*compensation if compensation != 1. else output
