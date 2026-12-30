"""Synthetic soundboard transients accompanying the grand piano strike."""
from __future__ import annotations

import numpy as np

from notes.engine.hammer import _block_mode

# Low/high mode frequencies (Hz), count, initial pressure in dB,
# prompt T60 (s), secondary T60 (s), slow share, delay (s).
_GROUPS = (
    (38., 122., 7, -39., .46, 1.38, .25, .011),
    (125., 345., 9, -34., .18, .83, .20, .002),
    (350., 920., 13, -28., .12, .59, .15, .0007),
    (935., 1790., 11, -29., .083, .55, .12, .0004),
    (1830., 3640., 11, -34., .068, .48, .10, .0003),
    (3700., 8500., 14, -52., .045, .36, .05, .0002),
)


def soundboard(n, sr, key, velocity, rng, *, bloom=0., treble_board=0., frame_softness=0.):
    """Free board modes and a delayed low thud, without the string carrier.

    Frequencies belong to a common board, not the played pitch. Strike
    position and small seed-dependent changes of participation colour
    repeated attacks. Levels are independent of note length. This is a
    parallel excitation model, not mechanical feedback into the string.
    """
    if n <= 0 or velocity <= 0:
        return np.zeros(n)
    out = np.zeros(n)
    treble = np.clip((key-42.)/39., 0., 1.)
    amount = bloom*np.interp(key, (30., 43., 57., 75., 87., 96.), (0., .55, 1., 1., .64, 0.))
    for index, (lo, hi, count, level, fast, slow, share, delay) in enumerate(_GROUPS):
        if treble_board and index == 5 and key > 95.:
            # The upper octave crosses the break between the last two
            # board bands. Keep a weak, slower response above 3.7 kHz.
            weight = treble_board * min(1., (key-95.)/10.)
            level += 14.*weight
            share += .19*weight
            slow += .52*weight
        if amount:
            # The low thud and the slower resonances need different envelopes.
            # Transfer more of the strike to the latter without adding a
            # second impulse or lengthening the hammer contact.
            delay *= 1. - amount * (.83 if index == 0 else .12)
            slow *= 1. + amount * (.52, .45, .34, .31, .28, .18)[index]
            share *= 1. + amount * (.55, .50, .58, .48, .33, .18)[index]
            level += amount * (-2.*treble, .3, .7, .4, -.7, -4.)[index]
        # The shorter modes respond more strongly to harder strokes.
        touch = (velocity/.65)**(1.05+.19*index)
        corner = (.40+.60*treble) if index < 3 else (.16+.84*treble)
        target = 10.**((level-21.)/20.)*touch*corner/.45
        start = round(sr*delay)
        size = min(max(0, n-start), round(sr*slow))
        offsets = np.arange(count)+index*17.
        freqs = np.geomspace(lo, hi, count)*(1.+.017*np.sin(2.399*offsets))
        weights = np.sin(offsets*1.791+key*.23)+rng.normal(0., .19, count)
        weights *= np.clip((.46-freqs/sr)/.07, 0., 1.)
        weights *= target*np.sqrt(2./count)*1.41
        if size == 0:
            continue
        band = np.zeros(size)
        for hz, gain in zip(freqs, weights, strict=True):
            if gain:
                omega = 2*np.pi*hz
                band += _block_mode(size, sr, 0., omega, -1j*gain*(1.-share), fast)
                band += _block_mode(size, sr, 0., omega, -1j*gain*share, slow)
        t = np.arange(size)/sr
        band *= (1.-np.exp(-t/.00047))*np.clip((slow-t)/.025, 0., 1.)
        if index == 0 and frame_softness:
            # The low frame knock on treble strikes builds more slowly
            # than the string attack. Preserve its late pressure and phase.
            weight = np.interp(key, (70., 76., 88., 94.), (0., 1., 1., 0.))
            u = np.clip((t+delay-.045)/.095, 0., 1.)
            band *= 10.**(-.5*frame_softness*weight*(1.-u*u*(3.-2.*u)))
        out[start:start+size] += band
    return out
