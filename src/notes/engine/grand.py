"""Broad register scaling of the hammer piano.

Effective action and modal radiation for a grand at close microphones.
Fit on 120 isolated strikes (Alexander Holm's Salamander Grand Piano v3,
CC BY 3.0). See tools/grand_audit.py. Only scalar corrections, with no
recorded signal, impulse response or phase.
"""
from __future__ import annotations

import numpy as np

# Effective hammer mass and stiffness are relative factors, not measurements.
KEYS=np.array([21.,27.,33.,39.,45.,51.,57.,63.,69.,75.,81.,87.,93.,99.,105.,108.])
MASS=[1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,.96,.89,.73,.60,.44,.38]
FELT=[1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.,1.15,1.9,3.8,8.5,12.]
STIFFNESS=np.array([253.,153.,97.,82.,84.,124.,183.,357.,566.,1087.,1615.,2936.,4527.,6287.,14698.,17900.])*1.e-6


# Smoothed median offsets of the Salamander fit keys in cents, relative
# to A4. C8 is an extrapolation from the last two measured A and D# keys.
_STRETCH = (-26., -19., -10.5, -9., -6.6, -4.1, -2., -1.5, 0., 1.1, 5.5, 8.6, 10., 16.6, 36.3, 46.)


def tuning_ratio(key, amount):
    """Stretch both sides of the keyboard around the score's unchanged A4."""
    cents = float(np.interp(key, KEYS, _STRETCH))
    return 2.**(amount*cents/1200.)


def unison_response(key, harmonics, detune, amount):
    """Relative weight and angular frequency ratio of the free partner.

    Smooth trends from sustained Salamander partials, not measured phases.
    Keep the default at the ends of the observed register and above H10.
    """
    if not 69. < key < 89.:
        return None
    amount *= min(1., (key - 69.) / 3.)
    region = (63., 78., 89.)
    orders = (1., 2., 4., 7., 10.)

    def surface(middle, high, default):
        anchors = [np.interp(key, region, (a, b, default))
                   for a, b in zip(middle, high, strict=True)]
        return default + amount * (np.interp(harmonics, orders, [*anchors, default]) - default)

    share = surface((.38, .34, .18, .18), (.30, .37, .33, .21), .23)
    span = surface((1.14, 1.34, 2., 2.1), (.9, .92, .95, 1.12), 1.)
    return share, np.exp2(detune * span / 1200.)


def string_scale():
    return tuple((int(k),float(b),0.,1.) for k,b in zip(KEYS,STIFFNESS,strict=True))


def action(key):
    """Shorter contact as the string becomes shorter in the upper octaves."""
    return float(np.interp(key,KEYS,MASS)),float(np.interp(key,KEYS,FELT))


# Log-frequency and partial-order terms shared across keys. The input
# for one voice is a vector of frequencies; for fitting, all inputs vary.
PITCH = (21.,33.,39.,51.,63.,72.,81.,87.,93.,99.,105.)
FREQ = (32.,46.,60.,78.,110.,162.,231.,340.,475.,680.,940.,1350.,1900.,2700.,3800.,5200.,7200.,9600.,13500.)
ORDER = (1.,2.,3.,4.,5.,7.,10.,15.,23.,36.,54.)


def _spline(x,knots):
    at = np.interp(x,knots,np.arange(len(knots)))
    return np.maximum(0.,1.-abs(at[:,None]-np.arange(len(knots))))


def design(key,velocity,h,hz):
    pitch=_spline(key,PITCH)
    tone=_spline(np.log2(hz),np.log2(FREQ))
    number=_spline(np.log2(h),np.log2(ORDER))
    power=(velocity-.60)[:,None]
    register=((key-62.)/36.)[:,None]
    treble=np.maximum(0.,register)
    gain=np.column_stack([pitch,tone,number,number*register,number*treble,
                          tone*treble, pitch*power,tone*power, number*power,
                          np.minimum(-.08,power)**2, np.maximum(.06,power)**2])
    rate=np.column_stack([pitch,tone,number,number*treble])
    fast=np.column_stack([pitch,tone,number])
    return gain,rate,fast


# Pressure in dB relative to the unshaped bridge, adjustment to decay
# rate in dB/s, and the total extra dB lost in the prompt response.
GAIN = np.array([
    2.96168, 2.61717, 2.67226, 5.44465, 11.21999, 11.57575, 12.12311, 12.53969, 8.43102,
    -1.25978, -4.56414, -5.11699, -3.83731, -6.66877, 9.72605, 9.27920, 11.93845, 6.34517,
    5.62684, 5.17697, 2.10967, -0.62052, 0.63478, -1.07150, -0.16739, 3.82057, 10.29225,
    11.04720, 5.01785, 0.22890, 14.58903, 10.41264, 8.36714, 9.17116, 1.44442, 12.47692,
    6.81819, 1.19523, -0.63758, 5.03399, -5.10971, -4.20559, 0.16289, 3.45253, 6.00173,
    0.55078, 10.43794, 13.35052, -3.45514, -9.89136, -10.19224, 4.08294, 10.61761, -2.74294,
    -5.38141, -6.25580, 8.55913, 6.99442, 4.17248, 2.45168, 0.23712, 0.00135, 0.00000,
    0.00000, 0.00000, 0.00000, 0.00000, 0.00000, 0.00000, -0.47253, -2.54187, -1.75193,
    4.50651, -0.84447, 0.21190, 5.35931, 9.95978, 4.43082, -1.65704, -0.84125, 2.16619,
    0.12824, -0.84741, -1.91711, -2.02040, 1.29276, 1.19917, 0.73334, 5.00058, 0.39178,
    -4.99148, 6.10155, 6.89272, 0.02225, -1.25344, -2.70885, -0.91130, -0.76606, -4.44777,
    -0.61762, 1.10897, -0.02020, 2.09402, 2.53620, 2.93676, 2.77015, 1.32968, -0.02784,
    2.95412, 4.72401, 1.98630, 0.12612, 0.18598, 0.99177, 0.46716, 0.55145, 0.79703,
    1.60420, 2.41631, 2.30139, 5.67082, -2.35429, -0.79632, -14.58673, 10.14640,
])
RATE = np.array([
    -1.92605, -0.33365, 1.79901, 2.10212, 0.20878, -0.51248, -3.21648, -4.54652, -5.80707,
    -10.11787, -0.69113, 4.07053, 1.65956, -1.24114, -0.11159, 0.71110, 4.79585, 1.56340,
    3.21408, 2.67205, -1.74702, -0.43296, -2.45824, -4.18714, -11.66666, -14.72562, -4.01151,
    -1.03516, -0.12203, 0.01113, -1.71125, -1.52448, -0.43399, -0.57235, 1.11197, -0.86468,
    -2.03904, -5.46680, -5.06177, -8.63768, 2.15871, -0.05470, -4.74055, -6.90967, 1.60647,
    -6.75169, -2.02825, -1.17357, -0.30240, -0.01982, -0.00007, 0.00000,
])
DROP = np.array([
    2.10702, 0.07483, -1.12894, -1.47960, 0.80148, -0.82685, 1.75861, -0.37449, 0.60748,
    5.69902, 4.93397, 4.67929, 4.17176, 4.41165, -5.49184, -4.96209, -3.61930, -2.72277,
    -3.12738, 2.31771, 2.19430, 1.92226, 5.15126, 3.74236, 6.59133, 0.97006, -1.56976,
    -1.87602, -0.64398, 0.03367, 8.27116, 6.70664, 2.50204, 0.78969, -1.29467, -0.31915,
    -0.13747, 0.71916, -2.56750, -5.72861, 3.23124,
])
for _table in (KEYS,STIFFNESS,GAIN,RATE,DROP):
    _table.flags.writeable=False


def touch_gain(key, velocity, h, amount):
    """Attenuate H3 and H4 on gentle strokes without darkening forte attacks."""
    third = np.interp(key, (61., 66., 79., 83.), (0., 1., 1., 0.))
    fourth = np.interp(key, (50., 59., 72., 78., 82.), (0., 1., 1., .4, 0.))
    soft = np.clip((.76 - velocity) / .60, 0., 1.)
    soft *= soft * (3. - 2. * soft)
    depth = 6. * third * (h == 3) + 3.4 * fourth * (h == 4)
    return 10. ** (-amount * soft * depth / 20.)


COLOUR_KEYS = tuple(range(21, 76, 6))
COLOUR_TOUCH = (.12, .45, .85)


def colour_offsets(profile, key, velocity):
    """Interpolate three octave-band corrections and fade out before the treble."""
    table = np.asarray(profile).reshape(len(COLOUR_KEYS), len(COLOUR_TOUCH), 3)
    row = np.array([np.interp(velocity, COLOUR_TOUCH, col) for col in table.transpose(0, 2, 1).reshape(-1, 3)])
    fade = np.clip((75.-key)/3., 0., 1.)
    return tuple(float(fade*np.interp(key, COLOUR_KEYS, col)) for col in row.reshape(-1, 3).T)


def felt_colour_gain(key, velocity, h, hz, amount):
    """Velocity-dependent upper-mode radiation, estimated on Salamander strikes.

    In the wound register a gentle strike excites much less short-wave
    motion. Around middle C the louder strikes need more of that motion.
    Keep the fundamental and the short treble strings unchanged.
    """
    keys = (21., 30., 42., 49., 57., 63., 70., 75.)
    gentle = np.interp(key, keys, (-17., -15., -9., -7., -6., -3., -2., 0.))
    medium = np.interp(key, keys, (-6., -3., -2., 1., 2., 3., 1., 0.))
    hard = np.interp(key, keys, (0., 0., 0., 3., 5., 5., 1., 0.))
    db = np.interp(velocity, (.12, .36, .76), (gentle, medium, hard))
    shelf = np.clip((hz-650.)/750., 0., 1.)
    return 10.**(amount*db*shelf**2*(3.-2.*shelf)*(h > 1)/20.)


def fundamental_loss(key, rates):
    """Additional dB/s at nominal sustain. Fade in above A3, blend near F#6."""
    middle, high = rates
    return float(np.interp(key, (57., 60., 88., 92.), (0., middle, middle, high)))


def modes(key,velocity,h,hz,decay,sustain,*,balanced=False,touch_voicing=0.,fundamental_db=0.):
    """Initial readout, slow T60 in seconds and prompt loss in dB.

    Fit rates in the 8-second nominal sustain convention, then scale
    the duration. Both losses are nonnegative, even outside the fit.
    """
    register=np.full_like(h,np.clip(key,21.,108.),dtype=float)
    touch=np.full_like(h,velocity,dtype=float)
    g,r,d=design(register,touch,h,hz)
    drop=d@DROP
    # Keep room for summing voices. Reference microphone level is arbitrary.
    gain=np.clip(g@GAIN-21.-.55*np.minimum(drop,0.),-32.,24.)
    # Short-wavelength, very high-order partials are strongly damped
    # in the wound strings. The strike point alone leaves excess wire buzz.
    taper = np.clip((hz-2350.)/1700., 0., 1.)
    amount = np.interp(key, (21.,33.,42.,50.,57.,63.,70.,75.), (10.,16.,26.,20.,12.,2.,3.,0.))
    gain -= amount*taper**2*(3.-2.*taper)*np.clip((h-2.)/5., 0., 1.)
    rate=np.minimum((60./decay)*(sustain/8.),42.+hz*.002)+r@RATE
    slow=60./np.maximum(3.+.002*hz,rate)*(sustain/8.)
    if fundamental_db:
        # Only the freely ringing fundamental changes. Limit a negative
        # correction to half its nominal loss even for very long sustains.
        original = 60./slow[0]
        slow[0] = 60./max(.5*original, original+fundamental_db*(8./sustain))
    gain=10.**(gain/20.)
    drop=np.clip(drop,0.,24.)
    if balanced:
        # A broader initial emphasis on H2-H4 and less prompt loss around
        # middle C. Ease both back out before the shortest treble strings.
        blend=np.interp(key,(36.,50.,63.,75.,85.),(0.,.75,.82,.39,0.))
        lift=np.array([0.,6.,4.,2.,0.])[np.minimum(h.astype(int)-1,4)]
        trim=np.interp(key,(30.,45.,57.,69.,75.,85.),(0.,1.4,2.,2.,1.6,0.))
        gain *= 10.**((blend*lift-trim)/20.)
        drop *= 1.-.6*blend
    if touch_voicing:
        gain *= touch_gain(key, velocity, h, touch_voicing)
    return gain,slow,drop


def build_up(wave,sr,key):
    """Reduce only the early transient, referenced to time from the strike."""
    amount=np.interp(key,(21.,33.,45.,63.,75.,87.),(.26,.12,.27,.39,.45,0.))
    if amount:
        wave *= 1.-amount*np.exp(-np.arange(len(wave))/(sr*.028))


def prompt(times,loss,sustain):
    return np.exp((np.log(10.)/20.)*loss*np.expm1(-times/(.16*sustain/8.)))
