"""Fit independent fundamental doublets from paired undamped piano notes."""

import numpy as np

from notes.engine.grand import tuning_ratio

_TIMES = np.arange(.08, 1.53, .04)


def _track(audio, sr, hz):
    x = np.atleast_2d(np.asarray(audio, dtype=float))
    if (x.ndim != 2 or not 1 <= len(x) <= 2 or x.shape[1] < round(1.6*sr)
            or not np.isfinite(x).all()):
        raise ValueError("need finite mono or stereo piano audio for 1.6 seconds")
    width = round(.08*sr)
    starts = np.rint(_TIMES*sr).astype(int)-width//2
    frames = np.lib.stride_tricks.sliding_window_view(x, width, axis=1)[:, starts]
    f = np.fft.rfftfreq(width, 1./sr)
    power = (abs(np.fft.rfft(frames*np.hanning(width)))**2).mean(axis=0)
    distance = abs(f-hz)/hz
    main = power[:, distance < .055].sum(1)
    side = power[:, (distance > .08) & (distance < .19)].sum(1)/2.
    valid = (main > 10.*side) & (main > max(main.max()*1.e-5, 1.e-14))
    return 10.*np.log10(main+1.e-18), valid


def _beats(hz, cents, share):
    # Average predicted power over the analysis window. The two strings
    # start together and the second gradually joins the free response.
    t = _TIMES[:, None]+np.linspace(-.04, .04, 13)
    mix = share[..., None, None]*(1.-np.exp(-t/.06))
    delta = hz*np.expm1(cents[..., None, None]*np.log(2.)/1200.)
    power = 1.-4.*mix*(1.-mix)*np.sin(np.pi*t*delta)**2
    return 10.*np.log10(np.average(power, axis=-1, weights=np.hanning(13)**2)+1.e-12)


def fit_treble_unisons(pairs, sr, *, detune=1.4, stretch=1., apply_loss=False):
    """Fit (key, cents, secondary share, loss dB/s) for Piano.grand.

    Each item is (MIDI key, recording, baseline synthesis) aligned at
    hammer contact, both channel-first and held for at least 1.6 s.
    Match the baseline detune and stretch_tuning. Use nominal sustain 8,
    no explicit unison count and no existing treble_unisons. Omit keys
    without at least 0.6 seconds of reliable fundamental measurements.
    Separate the decay slope from the beat estimate but leave the loss
    correction off by default. Enable apply_loss only after checking
    longer sustains, since the fitted rate also affects the release.
    """
    if type(apply_loss) is not bool:
        raise ValueError("apply_loss must be boolean")
    if (type(sr) is not int or not 16000 <= sr <= 192000 or type(detune) not in (int, float)
            or not 0 <= detune <= 8 or type(stretch) not in (int, float) or not 0 <= stretch <= 1):
        raise ValueError("invalid piano calibration settings")
    groups = {}
    for key, recorded, rendered in pairs:
        if type(key) is not int or not 89 <= key <= 108:
            raise ValueError("expected treble key 89..108")
        hz = 440.*2**((key-69)/12)*tuning_ratio(key, stretch)
        a, good = _track(recorded, sr, hz)
        b, active = _track(rendered, sr, hz)
        mask = good & active
        if mask.sum() < 16:
            continue
        residual = a-b
        groups.setdefault(key, []).append((mask, residual))
    rows = []
    for key, takes in sorted(groups.items()):
        hz = 440.*2**((key-69)/12)*tuning_ratio(key, stretch)
        cents, shares = np.meshgrid(np.linspace(.05, min(8., 1200.*np.log2(1.+10./hz)), 201),
                                    np.linspace(0., .48, 17))
        change = _beats(hz, cents, shares)-_beats(hz, np.asarray(detune), np.asarray(.23))
        scores, losses = [], []
        for mask, residual in takes:
            t = _TIMES[mask]-_TIMES[mask].mean()
            diff = change[..., mask]-residual[mask]
            loss = np.clip(np.sum(diff*t, axis=-1)/(t@t+.25), -8., 8.)
            error = diff-loss[..., None]*t
            error -= np.median(error, axis=-1, keepdims=True)
            scores.append(np.sqrt(1.+error**2).mean(axis=-1))
            losses.append(loss)
        score = np.mean(scores, axis=0)+.10*(shares-.23)**2
        i = np.unravel_index(score.argmin(), score.shape)
        rate = float(np.median(losses, axis=0)[i]) if apply_loss else 0.
        rows.append((key, float(cents[i]), float(shares[i]), rate))
    return tuple(rows)
