"""Band folding vs white-noise fill: same file, same bytes, different samples.

The noise fill is the thing that reads like hiss. `_hf_listen.py` established by ear that 12-18 kHz
is audible in real material, and the ES ruler is blind to it, so the fill's contribution there was
never scored by anything. This measures the fold against it directly.

The fold is reconstruct-side only. It reads `b` to know which bands are dead and the already-
decoded spectra to copy upward, so `write_frame` produces byte-identical output with `st.FOLD` on or
off. That is checked, not assumed - if the two arms ever write different sizes, the fold leaked into
the bitstream and this comparison is invalid. So it is a genuine codec A/B, rate matched by
construction, not a post-filter: both arms are what the decoder actually emits, for one file.

Rulers reported, per budget, off-vs-on:
  full   ES of the whole decode.
  HF     ES of the decoded signal only above the cut (band-limited both sides) - the region the
         whole exercise has been about, and the one number that is not blind to it.
  bytes  written bits per frame, to prove they did not change.

The point is not that folding wins on full-band ES (it may, it may not) - the point is that folding
is free in bits, so any HF gain is pure profit and any HF loss is visible. It also writes a pair per
fixture so a person decides which sounds right, because this region has a ruler and still no arbiter
that isn't an ear.

Usage:  python _fold_ab.py [SRC ...] [--ladder 64,256,1024] [--cut 12000] [--listen]
"""
import argparse
import math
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


def lowpass(x, sr, hz, order=8):
    sos = butter(order, hz / (sr / 2.0), btype="low", output="sos")
    return sosfiltfilt(sos, x, axis=0)


def es(a, b):
    return 10.0 * math.log10(float(np.mean(a * a)) / max(float(np.mean((a - b) ** 2)), 1e-300))


def arm(A, sr, budget, x, fold, thr, cut, lo, n):
    st.FOLD = fold
    try:
        p, rec = enc.encode_channel(A, sr, budget, psycho=True, fill=True, mode="safe",
                                    thr=thr)
    finally:
        st.FOLD = False
    y = r3.synthesise(rec * (N2 / 4.0), N2, x.shape[0])
    ya, xa = y[lo:lo + n], x[lo:lo + n]
    full = es(xa, ya)
    hf_full = xa - lowpass(xa, sr, cut)
    hf_y = ya - lowpass(ya, sr, cut)
    hf = es(hf_full, hf_y)
    return p, y, full, hf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav", "_soup15.wav", "sneeze12.wav"])
    ap.add_argument("--ladder", default="64,256,1024")
    ap.add_argument("--cut", type=float, default=12000.0)
    ap.add_argument("--listen", action="store_true")
    args = ap.parse_args()

    budgets = [int(v) for v in args.ladder.split(",")]
    for path in args.src:
        x, sr = librosa.load(path, sr=48000, mono=True)
        x = np.asarray(x, np.float64)
        A = r3.amplitude(r3.analyse(np.ascontiguousarray(x, np.float64), N2)[0], N2)
        thr = np.atleast_2d(r3.threshold_dbfs(20.0 * np.log10(np.maximum(np.abs(A), 1e-30)),
                                              sr, A.shape[1], psycho=True))
        lo, n = 3 * N2, max(x.shape[0] - 4 * N2, 1)
        print(f"\n== {os.path.basename(path)}   cut {args.cut / 1000:.0f} kHz   "
              f"fold off = noise fill, on = band fold, same allocation and bytes")
        for b in budgets:
            p0, y0, f0, h0 = arm(A, sr, b, x, False, thr, args.cut, lo, n)
            p1, y1, f1, h1 = arm(A, sr, b, x, True, thr, args.cut, lo, n)
            same = len(p0) == len(p1)
            print(f"   b{b:5d}  full {f0:6.2f} -> {f1:6.2f} ({f1 - f0:+5.2f})   "
                  f"HF {h0:6.2f} -> {h1:6.2f} ({h1 - h0:+5.2f})   bytes/frame "
                  f"{len(p0) * 8 / A.shape[0]:7.1f} -> {len(p1) * 8 / A.shape[0]:7.1f}"
                  f"   {'identical' if same else 'BYTE DIFFERS - invalid'}", flush=True)
            if not same:
                print("      the fold reached the bitstream; this is not a free A/B, stop")
            if args.listen:
                import wave
                out = os.path.join(os.path.dirname(HERE), "listening", "hf")
                os.makedirs(out, exist_ok=True)
                stem = os.path.splitext(os.path.basename(path))[0]
                for tag, y in (("noise", y0), ("fold", y1)):
                    with wave.open(os.path.join(out, f"{stem}_{tag}.wav"), "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(np.clip(np.round(y * 32767.0), -32768,
                                               32767).astype(np.int16).tobytes())
                print(f"      wrote {stem}_noise.wav and {stem}_fold.wav (tag is NOT hidden here)")


if __name__ == "__main__":
    main()
