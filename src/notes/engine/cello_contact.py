"""Calibrated open cello response for the existing additive bow model.

Good-sounds cello open strings, pack 4, Neumann, CC BY 4.0. See
tools/cello_contact_audit.py. Rows 1-4 are the intercepts for A, D, G,
C. Rows 5-7 are slopes for dynamics, contact position and speed. Only
log-level corrections in dB. No sampled waves, phases or impulses.
"""

from __future__ import annotations

import numpy as np

from notes.engine.bow_phrase import bow_response, response_gains

# Relative colour on the same pitch, fit to 31 pairs in the University
# of Iowa mf arco scales. Rows are C, G, D, A, and the original response.
_OPEN = (36, 43, 50, 57)
OPEN_PITCH = dict(zip("CGDA", _OPEN, strict=True))
_NAMES = ("C", "G", "D", "A", "neutral")
_ORDERS = (1, 2, 3, 4, 6, 8, 12, 16)
_COLOUR = (
    (2.11, 2., -.31, -.59, -.21, .25, -1.11, -1.30),
    (-.29, .03, 1.65, .39, -2.02, -.73, -.34, 1.53),
    (.89, .66, .63, .41, .84, -2.18, .23, -2.15),
    (-2.83, -2.75, -2.20, -.01, 1.44, 2.34, 1.34, 1.84),
    (0.,) * 8,
)


def check_string(name):
    if not isinstance(name, str) or name not in (*_NAMES, "auto"):
        raise ValueError("cello_string needs neutral, auto, C, G, D or A")
    return name


def _wire(name, pitch):
    if check_string(name) == "auto":
        name = _NAMES[max(0, int(np.searchsorted(_OPEN, pitch, side="right")) - 1)]
    index = _NAMES.index(name)
    if index < 4 and pitch < _OPEN[index]:
        raise ValueError(f"{pitch} is below open cello_string {name}")
    return index


# Joint fit on Iowa arco scales. The first term follows partial frequency,
# the second follows the number of octaves stopped above each open string.
_BRIDGE_HZ = (100., 200., 400., 800., 1200., 1800., 2500., 3500., 5000., 7500.)
_BRIDGE_DB = (-14.73, -1.40, -2.11, 1.77, .38, 5.56, 6.73, .83, -6.86, -4.94)
_STOP_DB = (
    (2.36, -.06, -1.13, -1.47, -2.49),
    (3.26, 1.01, .25, -1.55, -2.57),
    (4.13, 3.47, .33, -1.35, -.73),
    (4.74, 3.66, -.86, -1.24, -.80),
)


def _position_db(index, pitch, h):
    octaves = np.clip((pitch - _OPEN[index])/12., 0., 2.)
    hz = 440.*np.exp2((pitch-69.)/12.)*h
    bridge = np.interp(np.log2(hz), np.log2(_BRIDGE_HZ), _BRIDGE_DB)
    stopped = octaves*np.interp(h, (1, 2, 4, 8, 16), _STOP_DB[index])
    # Fade out beyond the register and partial orders covered in the fit.
    register = np.interp(pitch, (36., 43., 70., 76.), (0., 1., 1., 0.))
    return register * np.clip((24.-h)/8., 0., 1.) * np.clip(bridge+stopped, -8., 8.)


def _wire_gain(index, velocity, pitch, amount):
    if index == 4:
        return np.ones(80)
    # A shared bridge correction, estimated from the same mf notes. Roll
    # it off outside the observed partials. Forte brings the strings'
    # spectra closer together, particularly D and A.
    colour = np.array(_COLOUR[index])
    strength = np.interp(velocity, (.32, .65, .88), (1., .8, .35))
    common = np.array((-2., -.5, .5, 1.5, 2.25, 2.4, 2.4, 1.))
    curve = common + strength * colour
    h = np.arange(1, 81)
    db = np.interp(h, (*_ORDERS, 24), np.r_[curve, 0.])
    if amount:
        db += amount * _position_db(index, pitch, h)
    return 10.**(db/20.)


def _fingering_gain(name, velocity, pitch, amount, relative):
    index = _wire(name, pitch)
    if index == 4:
        return np.ones(80)
    gain = _wire_gain(index, velocity, pitch, amount)
    if relative:
        # Compare fingerings at the same written pitch and bow speed.
        # Divide before interpolation so a shared response cancels even
        # when both the reference string and the pitch change in a slur.
        reference = _wire("auto", pitch)
        gain /= _wire_gain(reference, velocity, pitch, amount)
    return gain


def string_responses(value):
    """Canonical per-string tables, also accepting JSON key/value pairs."""
    entries = value.items() if isinstance(value, dict) else value
    if not isinstance(value, (tuple, list, dict)):
        raise ValueError("string_responses requires pairs of strings and tables")
    tables = {}
    for pair in entries:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("string_responses requires pairs of strings and tables")
        name, rows = pair
        if name not in _NAMES[:4] or name in tables or not rows:
            raise ValueError("string_responses requires unique C, G, D or A with nonempty tables")
        tables[name] = bow_response(rows)
        for pitch, *_ in tables[name]:
            _wire(name, pitch)
    return tuple(sorted(tables.items()))


def string_path(voice, default):
    choice = voice.params.get("cello_string", default)
    path = voice.params.get("bow_points")
    if not path:
        return [_NAMES[_wire(choice, voice.pitch)]]
    names = voice.params.get("_cello_strings", (choice,)*len(path))
    return [_NAMES[_wire(default if name is None else name, voice.pitch + p[1])]
            for name, p in zip(names, path, strict=True)]


def response_path(voice, default, tables, fallback, t, pitches, velocities):
    """Blend in dB over the written transition, never switching on vibrato."""
    names = string_path(voice, default)
    selected = [tables.get(name, fallback) for name in names]
    if all(rows == selected[0] for rows in selected):
        return response_gains(selected[0], pitches, velocities) if selected[0] else np.empty((len(t), 0))
    knots = np.array([p[0] for p in voice.params["bow_points"]])
    right = np.clip(np.searchsorted(knots, t), 1, len(knots)-1)
    u = np.clip((t-knots[right-1])/(knots[right]-knots[right-1]), 0., 1.)
    weight = u*u*(3.-2.*u)
    width = max(len(rows[0])-2 for rows in selected if rows)
    db = np.zeros((len(t), width))
    for name in dict.fromkeys(names):
        rows = tables.get(name, fallback)
        if not rows:
            continue
        use = np.array([n == name for n in names])
        mix = (1.-weight)*use[right-1] + weight*use[right]
        active = mix > 0.
        if np.any(active):
            gain = response_gains(rows, pitches[active], velocities[active])
            db[active, :gain.shape[1]] += mix[active, None]*np.log(gain)
    return np.exp(db)


def string_gains(voice, default, t, amount=0., *, relative=False, calibrated=()):
    """Interpolate gain at written string changes, independent of vibrato."""
    choice = voice.params.get("cello_string", default)
    path = voice.params.get("bow_points")
    names = voice.params.get("_cello_strings")
    if names is None and choice == "neutral":
        return None
    if calibrated:
        names = ["neutral" if name in calibrated else name for name in string_path(voice, default)]
        if not path:
            choice = names[0]
    if not path:
        gain = _fingering_gain(choice, voice.vel, voice.pitch, amount, relative)
        if np.all(gain == 1.):
            return None
        return lambda k: gain[k-1]
    if names is None:
        names = (choice,) * len(path)
    table = np.array([
        _fingering_gain(default if name is None else name, p[2], voice.pitch + p[1], amount, relative)
        for name, p in zip(names, path, strict=True)
    ])
    if np.all(table == 1.):
        return None
    if np.all(table == table[0]):
        return lambda k: table[0, k-1]
    knots = np.array([point[0] for point in path])
    right = np.clip(np.searchsorted(knots, t), 1, len(knots)-1)
    u = np.clip((t-knots[right-1])/(knots[right]-knots[right-1]), 0., 1.)
    weight = u*u*(3.-2.*u)
    return lambda k: (1.-weight)*table[right-1, k-1] + weight*table[right, k-1]

HARMONICS = np.r_[np.arange(1.0, 21.0), 23.0, 31.0, 42.0, 55.0, 70.0]
COEFFICIENTS = np.array(
    [
        [
            -21.574,
            -10.017,
            -6.539,
            -18.345,
            -13.509,
            -21.404,
            5.139,
            -7.095,
            6.935,
            4.553,
            -2.182,
            0.337,
            -5.829,
            -5.305,
            1.842,
            -4.047,
            1.264,
            -1.833,
            -4.805,
            -3.945,
            -1.713,
            -3.616,
            0.612,
            0.000,
            0.000,
        ],
        [
            -6.771,
            -5.340,
            -1.251,
            -6.990,
            -12.035,
            -9.143,
            -9.127,
            -18.001,
            -16.357,
            4.116,
            1.215,
            -9.371,
            3.238,
            9.318,
            4.945,
            4.538,
            -0.888,
            -0.258,
            -0.868,
            -3.058,
            -2.930,
            -2.646,
            -0.869,
            4.916,
            0.000,
        ],
        [
            3.351,
            -14.179,
            -1.474,
            1.984,
            -21.722,
            0.143,
            -15.219,
            1.543,
            -7.094,
            -1.704,
            -7.517,
            -12.832,
            -2.830,
            -7.274,
            7.025,
            2.662,
            5.034,
            -12.155,
            -2.933,
            7.100,
            9.164,
            3.888,
            1.697,
            2.123,
            8.458,
        ],
        [
            -24.071,
            -7.150,
            -12.779,
            -0.342,
            9.548,
            0.860,
            -12.498,
            0.499,
            6.599,
            -7.170,
            -7.146,
            4.049,
            -21.110,
            -2.045,
            -5.647,
            -7.796,
            -18.052,
            -9.402,
            -13.588,
            -8.188,
            6.284,
            10.852,
            12.250,
            8.743,
            11.974,
        ],
        [
            -0.549,
            -0.964,
            -0.598,
            -0.865,
            -0.459,
            -1.111,
            0.239,
            -0.390,
            -0.336,
            -0.077,
            0.894,
            -0.197,
            1.446,
            0.360,
            0.833,
            0.376,
            1.079,
            0.685,
            2.205,
            0.951,
            0.924,
            0.567,
            0.573,
            -0.335,
            -0.677,
        ],
        [
            1.557,
            3.073,
            2.015,
            2.463,
            2.209,
            2.470,
            3.211,
            2.374,
            3.410,
            3.491,
            2.514,
            3.142,
            3.687,
            3.849,
            2.875,
            3.749,
            2.559,
            2.334,
            3.455,
            2.852,
            3.331,
            3.272,
            3.564,
            3.902,
            3.878,
        ],
        [
            3.179,
            4.068,
            3.022,
            3.805,
            3.146,
            3.186,
            3.028,
            2.902,
            1.987,
            3.091,
            2.296,
            3.255,
            3.702,
            2.746,
            2.571,
            2.386,
            3.865,
            2.220,
            2.710,
            3.394,
            2.791,
            2.089,
            1.716,
            1.383,
            2.331,
        ],
    ]
)
COEFFICIENTS.flags.writeable = False
HARMONICS.flags.writeable = False


def response_table(position, speed):
    """Expand four modal anchors into standard bow_response rows."""
    for name, value in [("bow_position", position), ("bow_speed", speed)]:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not -1.0 <= value <= 1.0
        ):
            raise ValueError(f"{name} must be finite in [-1,1]")
    table = []
    for j, key in enumerate((57.0, 50.0, 43.0, 36.0)):
        center = COEFFICIENTS[j] + position * COEFFICIENTS[5] + speed * COEFFICIENTS[6]
        for k, velocity in enumerate((0.5, 0.65, 0.8)):
            curve = center + (k - 1) * COEFFICIENTS[4]
            values = np.interp(np.arange(1.0, 81.0), HARMONICS, curve)
            table.append((key, velocity, *map(float, np.round(np.clip(values + 4.0, -24.0, 24.0), 4))))
    return tuple(sorted(table))


# Stopped notes: broad response in log Hz, plus a shared slope over
# harmonic order. Good-sounds pack 22, excluding all open pitches.
BODY_HZ = (63, 74, 89, 101, 119, 145, 170, 196, 224, 255, 293, 335, 385, 445, 515, 600, 700,
           810, 940, 1100, 1300, 1500, 1770, 2080, 2450, 2900, 3500, 4200, 5100, 6400, 8000)
ORDER = (1, 2, 3, 5, 8, 12, 18, 26, 40, 60, 80)
STOPPED = (

    -1.591, -2.941, 3.083, 1.496, 3.252, 3.762, 0.955, -1.457, 0.277, -4.207,
    2.110, 2.103, 2.023, -0.966, -2.914, -0.990, -2.454, -1.314, -6.263, -9.834,
    -5.026, 2.733, 1.802, 4.533, 2.527, 0.998, -0.273, 2.513, 1.229, 3.789,
    1.046, -4.104, -0.132, -0.353, 1.094, 0.846, -0.460, 1.056, 1.381, 0.634,
    0.038, 0.000,
)


def stopped_table():
    """Apply the frequency response without altering nominal harmonic power."""
    keys = np.arange(36., 70.)
    h = np.arange(1., 81.)
    f = 440.*np.exp2((keys[:, None]-69.)/12.)*h
    shape = np.interp(np.log2(f), np.log2(BODY_HZ), STOPPED[:len(BODY_HZ)])
    shape += np.interp(np.log2(h), np.log2(ORDER), STOPPED[len(BODY_HZ):])
    shape = np.clip(shape, -14., 14.)
    # Normalize at the fitted mf setting of BowedString. The common
    # pressure and expression controls are still applied during synthesis.
    body = .35+sum(g/(1.+((f-f0/2.2)/(w/2.2))**2)
                   for f0,w,g in ((460,100,.9),(550,90,.7),(2400,700,1.8)))
    power = (body*np.exp(-(h-1.)/(8+30*.55*.65))/h)**2
    change = 10.*np.log10((power*10.**(shape/10.)).sum(1)/power.sum(1))
    adjustment = np.clip(shape-change[:,None], -18., 18.)
    return tuple((float(key), .65, *map(float, row)) for key,row in zip(keys, adjustment, strict=True))
