"""Does slow-release fill hiss in the gaps, or is smoothing free?

A slow release lowers the frame-to-frame HF jumps - which is the pop - but it can do it by
*refusing to let go*: filling a frame where the source was genuinely silent with a decaying tail
from the previous loud frame. That shows up as the codec's HF envelope jumping *less than the
original*, which is a suspiciously good number: it means we are not matching the source, we are
averaging across it. The jump proxy would score that as an improvement. This checks the other
side - the noise floor inside the gaps the source actually has.

For each frame we compare the decoded HF energy against the original HF energy, and split frames
into "source was silent" (original HF below a low gate) and "source had content." If smoothing
raises the floor in the silent frames, it is buying smoothness with hiss, and that is a real cost
the jump number cannot see.

Usage:  python _fill_gap.py [SRC ...] [--budget 256]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import librosa
from scipy.signal import butter, sosfiltfilt

import rsc3_codec as r3
import rsc3_encode as enc
import rsc3_stream as st

N2 = 4096


def hf_env(x, sr, hz=12000.0):
    sos = butter(8, hz / (sr / 2.0), btype="high", output="sos")
    h = sosfiltfilt(sos, x, axis=0)
    fr = len(x) // N2
    return np.array([np.sqrt((h[k * N2:(k + 1) * N2] ** 2).mean() + 1e-20) for k in range(fr)])


_orig_band_fill_level = st.band_fill_level


def make_smooth(k_atk, rel):
    def wrap(A_band, W=None):
        cap = _orig_band_fill_level(A_band, W=W)
        k = max(int(k_atk), 1)
        run = cap.copy()
        for s in range(1, k):
            run = np.maximum(run, np.roll(cap, -s, axis=0))
        beta = np.exp(-1.0 / max(rel, 1e-3))
        lin = 10.0 ** (run / 10.0)
        out = np.empty_like(lin)
        prev = None
        for f in range(lin.shape[0]):
            prev = lin[f] if prev is None else np.maximum(lin[f], prev * beta)
            out[f] = prev
        return 10.0 * np.log10(np.maximum(out, 10 ** (st.FILL_FLOOR / 10.0)))
    return wrap


def decode(x, sr, A, budget, thr, smooth=None):
    global _orig_band_fill_level
    _orig_band_fill_level = st.band_fill_level
    if smooth is not None:
        st.band_fill_level = smooth
    try:
        p, rec = enc.encode_channel(A, sr, budget, psycho=True, fill=True, mode="safe", thr=thr)
    finally:
        st.band_fill_level = _orig_band_fill_level
    return r3.synthesise(rec * (N2 / 4.0), N2, x.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav", "_soup15.wav"])
    ap.add_argument("--budget", type=int, default=256)
    args = ap.parse_args()

    arms = [("ship", None), ("smooth k1 r10", (1, 10)), ("smooth k1 r20", (1, 20))]
    for path in args.src:
        p_in = path if os.path.isabs(path) else os.path.join(HERE, path)
        if not os.path.exists(p_in):
            print(f"SKIP {path}")
            continue
        x, sr = librosa.load(p_in, sr=48000, mono=True)
        x = np.asarray(x, np.float64)
        A = r3.amplitude(r3.analyse(np.ascontiguousarray(x, np.float64), N2)[0], N2)
        thr = np.atleast_2d(r3.threshold_dbfs(20.0 * np.log10(np.maximum(np.abs(A), 1e-30)),
                                              sr, A.shape[1], psycho=True))
        e_o = hf_env(x, sr)
        db_o = 20.0 * np.log10(e_o + 1e-12)
        # gate: a frame is "silent source" if its HF is below the frame that is, say, 35 dB under
        # the median of the loud frames. Pick the gate from the original itself, per file.
        loud = np.median(db_o[db_o > np.percentile(db_o, 70)])
        gate = loud - 35.0
        silent = db_o < gate
        print(f"\n== {os.path.basename(path)}   {silent.sum()}/{len(db_o)} frames are silent-source "
              f"(HF below {gate:.0f} dB)")
        for tag, cfg in arms:
            smooth = None if cfg is None else make_smooth(*cfg)
            y = decode(x, sr, A, args.budget, thr, smooth)
            e_d = 20.0 * np.log10(hf_env(y, sr) + 1e-12)
            # floor in silent frames: median decoded HF energy there, in dB.
            floor = np.median(e_d[silent])
            # also how loud the loud frames are (do not want to have squashed real content)
            loud_lvl = np.median(e_d[~silent])
            print(f"   {tag:15s}  decoded-HF floor in silent frames {floor:6.1f} dB   "
                  f"(orig {np.median(db_o[silent]):6.1f})   loud frames {loud_lvl:6.1f} "
                  f"(orig {loud:6.1f})", flush=True)


if __name__ == "__main__":
    main()
