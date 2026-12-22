"""
Excitation score for a pair of wavs.

ES is a ratio of waveform powers. A partial 40 dB under the file can be deleted
and ES still reads as clean, and noise that restores a band's spectrum reads as
worse than the hole it replaced, because uncorrelated samples add power. Neither
is what the file sounds like.

EAR averages, across short frames and across Glasberg-Moore cams, how many dB
the excitation misses the reference past a 1 dB difference. Each live cam counts
once. Lower is better and 0 means the patterns match. Skirts are 10 dB/cam
toward higher cams and 25 dB/cam toward lower ones, on the 0.00437 cam scale
ear_filter_share_db already uses. The codec's masker list is not an input: a
score that uses the allocator's own threshold cannot fail it.

The least-squares gain is fitted first and printed, the same rule as
gainfit_es.py. The fit is refused when the correlation is under 0.5. Below that
an uncorrelated error is about three times the signal, and the fit would scale
a noise fill toward zero and call the fill a hole. A coherent gain of any size
still comes out. A few samples of delay do not move EAR; waveform alignment
stays ES's job. A short smear shows up in p95; worst is the time average of
one cam, so a brief pre-echo does not become that cam. There is no forward
masking, so energy that arrives early is charged. This is not a MOS.

Run:  python rsc3_ear.py ref.wav test.wav
      python rsc3_ear.py --self-test
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.io import wavfile

# Glasberg and Moore 1990: z = 21.4 log10(1 + 0.00437 f). Same scale as
# ear_filter_share_db. The masking skirts in the codec stay on their own 0.006 axis.
CAM_A = 21.4
CAM_K = 0.00437
# Shallow toward higher cams, steep toward lower ones. Same dB/cam numbers the
# allocator uses, on this scale, not on the codec's ERB-rate.
UP_DB = 10.0
DOWN_DB = 25.0
# Intensity JND well above threshold is about 1 dB. Differences inside it do not vote.
JND_DB = 1.0
# Exposed is the share at least this far open. The mean already counts a 1 dB
# miss, and a noise fill's frame jitter sits just over that.
EXPOSED_DB = 3.0
# A deleted band is gone. Deeper than this is the same defect, and it stops one
# empty cam from outvoting the rest of the ear through the ratio floor.
CAP_DB = 40.0
# Cams this far under the file peak are not carrying signal.
ACTIVE_DB = 60.0
# Ratio floor under the file peak. A live cam against silence reads as the cap.
FLOOR_DB = 80.0
# Guard for the depth column's logarithm, in the analyzer's own power domain. It is NOT dBFS:
# the rfft here is unnormalised, so a full-scale sine already reads about +60 dB in these units.
# Depth itself is scale-free, being a ratio of two powers, so the number is meaningful as a
# delta and an ordering; only the absolute figure carries no physical claim. Below this, a cam
# is zero for the analyzer's purposes, so log() cannot take a step toward -inf.
DEPTH_FLOOR_DB = -160.0
# Bin spacing near 20 Hz, so a low cam (about 25 Hz) is not merged into its neighbour.
BIN_HZ = 20.0
# Uncorrelated error of about 3x the signal. Past this the least-squares gain is
# shrinking the file toward silence, not removing a level trim.
MIN_CORR = 0.5

LEGEND = (
    "ear, miss, over, worst, p95: dB past 1, lower is better. "
    "ear is the mean over live cams, worst is the worst cam's time average, "
    "p95 is the bad moment. "
    "depth is the same hole measured without the 40 dB cap, so a -90 dB cliff and a -30 dB "
    "attenuation stop printing the same number; maxdepth is the worst live cam's time average "
    "of that. Both stay out of ear, which is bounded so one empty cam cannot outvote the rest. "
    "exposed is the share of live cams at least 3 dB open. "
    "flat is |delta spectral flatness| where both sides have power "
    "(0 matches, 1 is a tone against noise). "
    "ES is gain-fitted, higher is better. gain is what the test was multiplied by."
)


def _cam(f):
    return CAM_A * np.log10(1.0 + CAM_K * np.asarray(f, np.float64))


def _hz(z):
    return (10.0 ** (np.asarray(z, np.float64) / CAM_A) - 1.0) / CAM_K


def _nfft(sr):
    n = 1 << int(np.round(np.log2(max(sr / BIN_HZ, 2.0))))
    return max(int(n), 512)


def _hann(n):
    i = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * i / n)


def _bin_bands(sr, nfft):
    """Cam index of every rfft bin except DC. DC is a recording offset, not a band."""
    k = np.arange(1, nfft // 2 + 1, dtype=np.float64)
    f = k * (sr / float(nfft))
    idx = np.floor(_cam(f)).astype(np.int32)
    return idx, int(idx.max()) + 1


def _skirts(e, up_db, down_db):
    """Add other cams' power. One step up is `up_db` down, one step down is `down_db` down.

    The band keeps its own power. An inclusive sum here would mask a cam with itself
    and hide a hole that sits next to nothing.
    """
    au = 10.0 ** (-up_db / 10.0)
    ad = 10.0 ** (-down_db / 10.0)
    up = np.zeros_like(e)
    acc = np.zeros(e.shape[0], np.float64)
    for i in range(1, e.shape[1]):
        acc = au * (acc + e[:, i - 1])
        up[:, i] = acc
    down = np.zeros_like(e)
    acc = np.zeros(e.shape[0], np.float64)
    for i in range(e.shape[1] - 2, -1, -1):
        acc = ad * (acc + e[:, i + 1])
        down[:, i] = acc
    return e + up + down


def _integrate(power, idx, nband):
    e = np.zeros((power.shape[0], nband), np.float64)
    np.add.at(e.T, idx, power.T)
    return e


def _sfm(power, idx, nband, counts):
    """Geometric mean over arithmetic mean of the bins in each cam. 0 is a tone, 1 is flat."""
    wide = counts >= 4
    sfm = np.ones((power.shape[0], nband), np.float64)
    if not wide.any():
        return sfm
    logp = np.log(np.maximum(power, 1e-30))
    sum_log = np.zeros((power.shape[0], nband), np.float64)
    sum_p = np.zeros((power.shape[0], nband), np.float64)
    np.add.at(sum_log.T, idx, logp.T)
    np.add.at(sum_p.T, idx, power.T)
    c = counts[wide]
    geo = np.exp(sum_log[:, wide] / c)
    arith = np.maximum(sum_p[:, wide] / c, 1e-30)
    sfm[:, wide] = np.clip(geo / arith, 0.0, 1.0)
    return sfm


def _stft_power(x, nfft, hop, window, idx, nband):
    nfr = 1 + (len(x) - nfft) // hop
    if nfr < 1:
        raise ValueError("signal is shorter than one analysis window after the edge trim")
    exc = np.empty((nfr, nband), np.float64)
    own = np.empty((nfr, nband), np.float64)
    flat = np.empty((nfr, nband), np.float64)
    counts = np.bincount(idx, minlength=nband).astype(np.float64)
    step = 128
    for s in range(0, nfr, step):
        e = min(s + step, nfr)
        base = s * hop
        take = np.arange(e - s)[:, None] * hop + np.arange(nfft)
        spec = np.fft.rfft(x[base + take] * window, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2)[:, 1:]
        if power.shape[1] != idx.shape[0]:
            raise RuntimeError("bin map does not match the fft")
        # `own` is this band's power alone. The excitation that `miss` and `over` score is
        # `own` plus the skirts, and that is where the depth of a hole hides: no cam's
        # excitation can fall below what its neighbours leak into it, so deleting a band and
        # attenuating it 90 dB print the same excitation. Depth is measured on `own`.
        own[s:e] = _integrate(power, idx, nband)
        exc[s:e] = _skirts(own[s:e], UP_DB, DOWN_DB)
        flat[s:e] = _sfm(power, idx, nband, counts)
    return exc, flat, counts, own


def _excess(num, den):
    db = 10.0 * np.log10(num / den)
    return np.maximum(np.minimum(db, CAP_DB) - JND_DB, 0.0)


def _depth(own_ref, own_test):
    """The hole's real depth, on the band's own power: no skirt, no knee, no ceiling.

    `ear` is bounded on purpose, because an uncapped mean lets one empty cam outvote the rest
    of the ear. Bounding it is not why a −90 dB hole and a deleted band print the same number,
    though: the excitation `miss` scores is the band's own power plus the neighbouring cams'
    skirts, and a cam's skirt floor is well above any attenuation, so a hole cannot read deeper
    than the leakage that fills it. Measured on the band's own power it can. Reported beside the
    bounded number rather than replacing it, so every EAR figure already in the README still
    means what it said.
    """
    abs_lin = 10.0 ** (DEPTH_FLOOR_DB / 10.0)
    ref = np.maximum(own_ref, abs_lin)
    return np.maximum(10.0 * np.log10(ref / np.maximum(own_test, abs_lin)) - JND_DB, 0.0)


def _gain(x, y):
    """Scalar least squares, g in (x - g y). Refused when the files do not correlate."""
    xx = float(np.dot(x, x))
    yy = float(np.dot(y, y))
    xy = float(np.dot(x, y))
    if xx < 1e-20 or yy < 1e-20:
        return 1.0, 0.0, True
    corr = xy / np.sqrt(xx * yy)
    if abs(corr) < MIN_CORR:
        return 1.0, corr, True
    return xy / yy, corr, False


def _es(x, y):
    num = float(np.dot(x, x))
    den = float(np.dot(x - y, x - y))
    if num <= 0.0:
        return 0.0
    if den <= num * 1e-12:
        return 120.0
    return 10.0 * np.log10(num / den)


def _empty():
    return {
        "ear": 0.0, "miss": 0.0, "over": 0.0, "worst": 0.0, "p95": 0.0,
        "exposed": 0.0, "flat": 0.0, "gain": 1.0, "gain_db": 0.0,
        "depth": 0.0, "maxdepth": 0.0,
        "polarity": 1, "gain_rejected": False, "fitted": True, "corr": 1.0, "es": 120.0,
        "seconds": 0.0, "cams": 0, "frames": 0, "silent": True,
    }


def score_mono(x, y, sr, fit=True):
    """One channel. `x` is the reference. Returns the EAR record for the trimmed overlap."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    n = min(len(x), len(y))
    x = np.ascontiguousarray(x[:n])
    y = np.ascontiguousarray(y[:n])
    nfft = _nfft(sr)
    if n < 4 * nfft:
        raise ValueError(
            f"need at least {4 * nfft} samples at {sr} Hz "
            f"({4 * nfft / sr:.2f} s), got {n}"
        )
    x = x[nfft:-nfft]
    y = y[nfft:-nfft]
    g, corr, rejected = _gain(x, y)
    applied = g if (fit and not rejected) else 1.0
    y = y * applied
    es = _es(x, y)
    hop = nfft // 4
    window = _hann(nfft)
    idx, nband = _bin_bands(sr, nfft)
    er, fr, counts, own_r = _stft_power(x, nfft, hop, window, idx, nband)
    et, ft, _, own_t = _stft_power(y, nfft, hop, window, idx, nband)
    has = counts > 0
    peak = float(max(er.max(), et.max(), 1e-30))
    floor = peak * 10.0 ** (-FLOOR_DB / 10.0)
    active = ((er > peak * 10.0 ** (-ACTIVE_DB / 10.0))
              | (et > peak * 10.0 ** (-ACTIVE_DB / 10.0)))
    active[:, ~has] = False
    miss = _excess(np.maximum(er, floor), np.maximum(et, floor))
    over = _excess(np.maximum(et, floor), np.maximum(er, floor))
    depth = _depth(own_r, own_t)
    excess = miss + over
    rec = _empty()
    rec.update({
        "gain": float(applied),
        "gain_db": float(20.0 * np.log10(max(abs(applied), 1e-12))),
        "polarity": -1 if applied < 0.0 else 1,
        "gain_rejected": bool(rejected),
        "fitted": bool(fit and not rejected),
        "corr": float(corr),
        "es": float(es),
        "seconds": float(len(x) / sr),
        "silent": True,
    })
    if not rec["fitted"]:
        rec["gain_db"] = 0.0
        rec["polarity"] = 1
    frames = np.flatnonzero(active.any(axis=1))
    if frames.size == 0:
        return rec
    count = active.sum(axis=1).astype(np.float64)

    def _frame_mean(v):
        return (v * active).sum(axis=1)[frames] / count[frames]

    fm = _frame_mean(excess)
    mm = _frame_mean(miss)
    om = _frame_mean(over)
    cam_n = active.sum(axis=0)
    live = cam_n > 0
    cam_mean = np.zeros(nband, np.float64)
    cam_mean[live] = (excess * active).sum(axis=0)[live] / cam_n[live]
    depth_mean = np.zeros(nband, np.float64)
    depth_mean[live] = (depth * active).sum(axis=0)[live] / cam_n[live]
    # Flatness is texture. A hole has no spectrum to be tonal or noisy, so a cam
    # only votes when both sides are actually carrying power.
    thr = peak * 10.0 ** (-ACTIVE_DB / 10.0)
    both = (er > thr) & (et > thr)
    both[:, ~(has & (counts >= 4))] = False
    if both.any():
        flat = float(np.abs(fr - ft)[both].mean())
    else:
        flat = 0.0
    past = excess >= EXPOSED_DB
    rec.update({
        "ear": float(fm.mean()),
        "miss": float(mm.mean()),
        "over": float(om.mean()),
        "worst": float(cam_mean[live].max()),
        "p95": float(np.percentile(fm, 95)),
        "exposed": float(past.mean()),
        "depth": float(_frame_mean(depth).mean()),
        "maxdepth": float(depth_mean[live].max()),
        "flat": flat,
        "cams": int(live.sum()),
        "frames": int(frames.size),
        "silent": False,
    })
    return rec


def score(x, y, sr, fit=True):
    """Channels scored separately. EAR is the mean across channels, worst is the max."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]
    ch = min(x.shape[1], y.shape[1])
    rows = [score_mono(x[:, c], y[:, c], sr, fit=fit) for c in range(ch)]
    out = dict(rows[0])
    out["channels"] = rows
    out["channel_mismatch"] = int(x.shape[1] != y.shape[1])
    if len(rows) == 1:
        return out
    keys = ("ear", "miss", "over", "exposed", "flat", "depth")
    for k in keys:
        out[k] = float(np.mean([r[k] for r in rows]))
    out["worst"] = float(max(r["worst"] for r in rows))
    out["maxdepth"] = float(max(r["maxdepth"] for r in rows))
    out["p95"] = float(max(r["p95"] for r in rows))
    out["gain_db"] = float(np.mean([r["gain_db"] for r in rows]))
    out["gain_rejected"] = any(r["gain_rejected"] for r in rows)
    out["fitted"] = all(r["fitted"] for r in rows)
    if out["gain_rejected"]:
        out["corr"] = next(r["corr"] for r in rows if r["gain_rejected"])
    num = den = 0.0
    for c in range(ch):
        a = np.asarray(x[:min(len(x), len(y)), c], np.float64)
        b = np.asarray(y[:min(len(x), len(y)), c], np.float64)
        nfft = _nfft(sr)
        a = a[nfft:-nfft]
        b = b[nfft:-nfft]
        g = rows[c]["gain"]
        b = b * g
        num += float(np.dot(a, a))
        den += float(np.dot(a - b, a - b))
    out["es"] = 120.0 if den <= num * 1e-12 else 10.0 * np.log10(num / max(den, 1e-30))
    return out


def read_wav(path):
    sr, raw = wavfile.read(path)
    if raw.dtype == np.int16:
        x = raw.astype(np.float64) / 32768.0
    elif raw.dtype == np.int32:
        x = raw.astype(np.float64) / 2147483648.0
    else:
        x = np.asarray(raw, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    return x, int(sr)


def _fmt_es(es):
    if es >= 120.0:
        return "   inf"
    return f"{es:6.1f}"


def _fmt_gain(rec):
    if rec["gain_rejected"]:
        return f"gain not fitted (corr {rec['corr']:+.2f})"
    if not rec["fitted"]:
        return "gain not fitted"
    flip = "  polarity inverted" if rec["polarity"] < 0 else ""
    return f"gain {rec['gain_db']:+.2f} dB{flip}"


def _line(rec):
    return (
        f"ear {rec['ear']:6.2f}   miss {rec['miss']:6.2f}   over {rec['over']:6.2f}   "
        f"worst {rec['worst']:6.2f}   p95 {rec['p95']:6.2f}   "
        f"depth {rec['depth']:6.1f}   maxdepth {rec['maxdepth']:6.1f}   "
        f"exposed {100.0 * rec['exposed']:5.1f}%   flat {rec['flat']:4.2f}   "
        f"ES {_fmt_es(rec['es'])}"
    )


def _report(ref, test, rec, dropped):
    ch = len(rec["channels"])
    print(
        f"{os.path.basename(ref)} vs {os.path.basename(test)}   "
        f"{rec['seconds']:.2f} s scored   "
        + (f"{dropped} samples not scored   " if dropped else "")
        + f"{ch} ch   {_fmt_gain(rec)}"
    )
    print(f"  {_line(rec)}")
    if ch > 1:
        for i, row in enumerate(rec["channels"]):
            print(f"  ch {i + 1}  {_line(row)}   {_fmt_gain(row)}")
    print(LEGEND)


def _bandpass(x, sr, f0, f1):
    n = len(x)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    spec[(f < f0) | (f > f1)] = 0.0
    return np.fft.irfft(spec, n=n)


def _same_spectrum(x, rng):
    """Different waveform, same full-file magnitude. A hole and this are the ES trap."""
    n = len(x)
    spec = np.fft.rfft(x)
    mag = np.abs(spec)
    phase = rng.uniform(-np.pi, np.pi, size=mag.shape[0])
    phase[0] = 0.0
    if n % 2 == 0:
        phase[-1] = 0.0
    y = np.fft.irfft(mag * np.exp(1j * phase), n=n)
    scale = np.sqrt(np.mean(x * x) / max(float(np.mean(y * y)), 1e-30))
    return y * scale


def _cam_noise(sr, n, freq, rms, rng):
    z0 = float(np.floor(_cam(freq)))
    noise = _bandpass(rng.normal(size=n), sr, float(_hz(z0)), float(_hz(z0 + 1.0)))
    return noise * (rms / max(float(np.sqrt(np.mean(noise * noise))), 1e-30))


def self_test():
    """Synthetic probes. ES and EAR have to disagree on the two cases ES is known to miss."""
    fails = []
    sr = 48000

    def check(cond, msg):
        if not cond:
            fails.append(msg)

    e = np.zeros((1, 20), np.float64)
    e[0, 10] = 1.0
    got = _skirts(e, UP_DB, DOWN_DB)
    check(abs(got[0, 10] - 1.0) < 1e-12, f"own power changed: {got[0, 10]}")
    check(abs(10.0 * np.log10(got[0, 11]) - -UP_DB) < 1e-6, "up skirt is not 10 dB/cam")
    check(abs(10.0 * np.log10(got[0, 12]) - -2 * UP_DB) < 1e-6, "up skirt is not linear")
    check(abs(10.0 * np.log10(got[0, 9]) - -DOWN_DB) < 1e-6, "down skirt is not 25 dB/cam")
    check(abs(float(_cam(1000.0)) - 15.62) < 0.05, f"1 kHz cam is {float(_cam(1000.0))}")

    def run(name, x, y, **kw):
        rec = score(x, y, sr, **kw)
        parts = rec["miss"] + rec["over"]
        print(f"{name:18} {_line(rec)}   {_fmt_gain(rec)}")
        check(abs(parts - rec["ear"]) < 1e-6, f"{name}: miss+over {parts} != ear {rec['ear']}")
        check(np.isfinite(rec["ear"]), f"{name}: ear is not finite")
        check(np.isfinite(rec["depth"]) and np.isfinite(rec["maxdepth"]),
              f"{name}: depth is not finite")
        check(rec["depth"] >= 0.0, f"{name}: depth is negative")
        return rec

    n = sr * 2
    t = np.arange(n) / sr
    tone = np.sin(2.0 * np.pi * 440.0 * t)
    print(LEGEND)
    ident = run("identity", tone, tone.copy())
    check(ident["ear"] < 0.05 and ident["worst"] < 0.05, "identity is not silent")
    check(ident["es"] >= 100.0, "identity waveform residual is not ~0")

    quiet = tone * 10.0 ** (-6.0 / 20.0)
    lev = run("decode -6 dB", tone, quiet)
    check(abs(lev["gain_db"] - 6.0) < 0.05, f"-6 dB correction was {lev['gain_db']}")
    check(lev["ear"] < 0.05 and not lev["gain_rejected"], "-6 dB still charged as error")

    quiet20 = tone * 10.0 ** (-20.0 / 20.0)
    lev20 = run("decode -20 dB", tone, quiet20)
    check(abs(lev20["gain_db"] - 20.0) < 0.05, f"-20 dB correction was {lev20['gain_db']}")
    check(lev20["ear"] < 0.05, "-20 dB coherent gain was charged")

    pol = run("polarity", tone, -tone)
    check(pol["ear"] < 0.05 and pol["polarity"] < 0, "polarity flip was charged")

    stereo = run("stereo", np.column_stack([tone, tone]), np.column_stack([tone, quiet]))
    check(stereo["ear"] < 0.05 and len(stereo["channels"]) == 2, "stereo identity failed")
    check(abs(stereo["channels"][1]["gain_db"] - 6.0) < 0.05, "per-channel gain was not fitted")

    # Loud low partial plus one at -40 dB. Deleting the quiet one leaves ES near 40 dB.
    partial = (np.sin(2.0 * np.pi * 200.0 * t)
               + 0.01 * np.sin(2.0 * np.pi * 8000.0 * t))
    kept = np.sin(2.0 * np.pi * 200.0 * t)
    gone = run("quiet partial gone", partial, kept)
    check(gone["es"] > 35.0, f"ES saw the quiet partial ({gone['es']:.1f}), the probe is wrong")
    check(gone["worst"] > 25.0, f"worst cam did not notice the partial ({gone['worst']:.1f})")
    check(1.0 < gone["ear"] < gone["worst"] - 10.0,
          f"ear {gone['ear']:.2f} / worst {gone['worst']:.2f} are not split")
    check(0.05 < gone["exposed"] < 0.5,
          f"quiet partial exposed fraction is {100 * gone['exposed']:.0f}%")

    rng = np.random.default_rng(0)
    band = _bandpass(rng.normal(size=n), sr, 2000.0, 8000.0)
    hole = run("band hole", band, np.zeros(n))
    fill = run("same spectrum", band, _same_spectrum(band, rng))
    check(hole["es"] > fill["es"] + 2.0,
          f"ES did not prefer the hole ({hole['es']:.1f}) over the fill ({fill['es']:.1f})")
    check(fill["ear"] < 2.0 and hole["ear"] > 20.0,
          f"EAR did not prefer the fill ({fill['ear']:.2f}) over the hole ({hole['ear']:.2f})")
    check(fill["gain_rejected"], "same-spectrum fill was gain-fitted toward silence")
    check(fill["exposed"] < 0.15, f"same-spectrum fill looks open ({100 * fill['exposed']:.0f}%)")

    sine = np.sin(2.0 * np.pi * 3000.0 * t)
    noise = _cam_noise(sr, n, 3000.0, 1.0 / np.sqrt(2.0), np.random.default_rng(1))
    tone_hole = run("sine removed", sine, np.zeros(n))
    tone_noise = run("sine to noise", sine, noise)
    check(tone_noise["flat"] > 0.25 and ident["flat"] < 0.05,
          f"flatness did not move ({tone_noise['flat']:.2f}, identity {ident['flat']:.2f})")
    check(tone_noise["ear"] < 4.0 and tone_hole["ear"] > 20.0,
          f"noise fill scored like deleting the sine ({tone_noise['ear']:.2f} vs {tone_hole['ear']:.2f})")

    delayed = np.zeros(n)
    delayed[1:] = sine[:-1]
    lag = run("1-sample delay", sine, delayed)
    check(lag["ear"] < 0.5, f"1-sample delay moved EAR by {lag['ear']:.2f}")
    check(lag["es"] < 15.0, f"1-sample delay left ES at {lag['es']:.1f}")

    wide = _bandpass(rng.normal(size=n), sr, 200.0, 8000.0)
    spec = np.fft.rfft(wide)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    high = freqs >= 4000.0
    mild_s = spec.copy()
    bad_s = spec.copy()
    mild_s[high] *= 10.0 ** (-6.0 / 20.0)
    bad_s[high] *= 10.0 ** (-24.0 / 20.0)
    mild = np.fft.irfft(mild_s, n=n)
    bad = np.fft.irfft(bad_s, n=n)
    mrec = run("high -6 dB", wide, mild)
    brec = run("high -24 dB", wide, bad)
    deep_s = spec.copy()
    deep_s[high] *= 10.0 ** (-60.0 / 20.0)
    drec = run("high -60 dB", wide, np.fft.irfft(deep_s, n=n))
    check(brec["ear"] > mrec["ear"] + 1.0,
          f"deeper cut did not score worse ({brec['ear']:.2f} vs {mrec['ear']:.2f})")
    check(mrec["ear"] > 0.3, f"-6 dB cut was inaudible to EAR ({mrec['ear']:.2f})")
    # The property `depth` exists to have: past 40 dB the bounded score stops moving, so three
    # cuts that a listener can rank have to keep ranking on the uncapped column.
    check(mrec["depth"] < brec["depth"] < drec["depth"],
          f"depth did not rank the cuts ({mrec['depth']:.1f} / {brec['depth']:.1f}"
          f" / {drec['depth']:.1f})")
    check(drec["depth"] > brec["depth"] + 1.0,
          f"depth saturated on the deep cut ({drec['depth']:.1f} vs {brec['depth']:.1f})")

    extra = _bandpass(rng.normal(size=n), sr, 200.0, 8000.0)
    extra *= np.sqrt(np.mean(wide * wide) / max(float(np.mean(extra * extra)), 1e-30))
    extra *= 10.0 ** (-20.0 / 20.0)
    bury = run("noise -20 dB", wide, wide + extra)
    check(bury["ear"] < 0.5, f"-20 dB in-band noise scored {bury['ear']:.2f}")

    nfft = _nfft(sr)
    burst_at = n // 2
    burst_len = nfft * 2
    burst = np.random.default_rng(2).normal(size=burst_len)
    click = np.zeros(n)
    click[burst_at:burst_at + burst_len] = burst
    smear = click.copy()
    smear[burst_at - nfft:burst_at] += 0.25 * burst[:nfft]
    pre = run("pre-echo -12 dB", click, smear)
    check(pre["p95"] > 8.0 and pre["ear"] > 3.0,
          f"pre-echo did not show (ear {pre['ear']:.2f}, p95 {pre['p95']:.2f})")

    if fails:
        print(f"FAIL  {len(fails)}")
        for msg in fails:
            print(f"  {msg}")
        return 1
    print("pass")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="EAR excitation score of two wavs. Lower is better.")
    ap.add_argument("ref", nargs="?", help="reference wav")
    ap.add_argument("test", nargs="?", help="decoded wav")
    ap.add_argument("--self-test", action="store_true",
                    help="run the synthetic probes that ES fails")
    ap.add_argument("--no-gain", action="store_true",
                    help="do not remove a coherent level offset")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.ref or not args.test:
        ap.error("need ref.wav and test.wav, or --self-test")
    x, sr = read_wav(args.ref)
    y, sr2 = read_wav(args.test)
    if sr != sr2:
        print(f"ear: sample rates differ ({sr} vs {sr2})", file=sys.stderr)
        return 1
    if x.shape[1] != y.shape[1]:
        print(f"ear: channel counts differ ({x.shape[1]} vs {y.shape[1]}), "
              f"scoring {min(x.shape[1], y.shape[1])}", file=sys.stderr)
    dropped = abs(len(x) - len(y))
    try:
        rec = score(x, y, sr, fit=not args.no_gain)
    except ValueError as exc:
        print(f"ear: {exc}", file=sys.stderr)
        return 1
    _report(args.ref, args.test, rec, dropped)
    return 0


if __name__ == "__main__":
    sys.exit(main())
