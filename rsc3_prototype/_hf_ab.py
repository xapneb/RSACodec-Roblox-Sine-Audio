"""Is anything above 10 kHz actually audible, or are we paying to render noise?

The last three rulers on this region disagreed with the container, which means none of them is a
good arbiter for high-frequency spend. So build the cheap one and let it settle the question before
any further lever gets built. It is nearly free, and it changes no codec:

  Decode a file once. The decoded samples are y. Lowpass y at CUTOFF -> y_lp. Same bytes, so the
  rate is matched by construction - no ladder, no padding, no second arm. y - y_lp is exactly the
  content the codec put above 10 kHz, and nothing else about it.

The A/B that matters is not "does y have HF energy" - of course it does, half of it is the original
and half is whatever the mantissas failed to reach. The question is whether that HF component is
*signal* or *noise*. So score y_hf = y - y_lp against x_hf = x - lowpass(x), the original's own
content up there:

  - If y_hf tracks x_hf, the HF is real audio and a cheaper description of the bands that carry it
    would help, because cutting it would be audible.
  - If y_hf is uncorrelated with x_hf, it is quantization noise standing where signal was supposed
    to be, and no description lever helps - what helps is not spending there at all.

Three numbers come out, all on the same bytes:

  full    ES of y against x, the whole band. The normal quality number.
  LF      ES of y_lp against lowpass(x): what you get if the >CUTOFF content is simply dropped.
          If this matches `full` to a tenth of a dB, the HF is buying you a tenth of a dB.
  HF-SNR  10 log10 of (energy of x_hf) / (energy of x_hf - y_hf). This is the arbiter. It is the
          signal-to-noise of the codec's high band measured against the original's high band, so
          it says whether anything above the cut is information or is the residual.

It reads the recon `encode_channel` returns, which is built by reconstruct_bands - the decoder's own
call - so it is the waveform that would be played, and bytes are len(payload), what is on disk. The
lowpass is a Butterworth on the output, applied identically to y and x so the split is symmetric.

Usage:  python _hf_ab.py [SRC ...] [--ladder 64,256,1024] [--cut 10000]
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

N2 = 4096


def lowpass(x, sr, cutoff, order=8):
    """Zero-phase cut, used identically on the decoded and the original signal so the subtraction
    on each side is the same filter and the residual is a band and not a filter mismatch."""
    sos = butter(order, cutoff / (sr / 2.0), btype="low", output="sos")
    return sosfiltfilt(sos, x, axis=0)


def es(sig_a, sig_b):
    return 10.0 * math.log10(float(np.mean(sig_a * sig_a)) /
                             max(float(np.mean((sig_a - sig_b) ** 2)), 1e-300))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav", "_soup15.wav"])
    ap.add_argument("--ladder", default="64,256,1024")
    ap.add_argument("--cut", type=float, default=10000.0)
    args = ap.parse_args()

    budgets = [int(v) for v in args.ladder.split(",")]
    for path in args.src:
        x, sr = librosa.load(path, sr=48000, mono=True)
        x = np.asarray(x, np.float64)
        A = r3.amplitude(r3.analyse(np.ascontiguousarray(x, np.float64), N2)[0], N2)
        nfr = A.shape[0]
        dur = x.shape[0] / sr
        x_hf = x - lowpass(x, sr, args.cut)
        hf_sig = float(np.mean(x_hf * x_hf))
        print(f"\n== {os.path.basename(path)}   {sr} Hz   cut {args.cut / 1000:.0f} kHz   "
              f"original HF energy {10 * math.log10(max(hf_sig, 1e-300)):6.2f} dBFS "
              f"({100 * hf_sig / max(float(np.mean(x * x)), 1e-300):5.2f}% of total)")
        print("   full = ES of the decode   LF = ES if the band above the cut is dropped   "
              "HF-SNR = is the high band signal or noise")
        for b in budgets:
            p, rec = enc.encode_channel(A, sr, b, psycho=True, fill=True, mode="safe")
            y = r3.synthesise(rec * (N2 / 4.0), N2, x.shape[0])
            # Trim the analysis window away from the transform's edges, same convention as the
            # other quality scripts, so an edge ramp is not mistaken for a high band.
            lo, n = 3 * N2, x.shape[0] - 4 * N2
            xa, ya = x[lo:lo + n], y[lo:lo + n]
            y_lp = lowpass(y, sr, args.cut)[lo:lo + n]
            x_lp = lowpass(x, sr, args.cut)[lo:lo + n]
            y_hf = ya - lowpass(y, sr, args.cut)[lo:lo + n]
            x_hfc = x_hf[lo:lo + n]
            err_hf = float(np.mean((x_hfc - y_hf) ** 2))
            hsnr = 10.0 * math.log10(max(float(np.mean(x_hfc * x_hfc)), 1e-300) /
                                     max(err_hf, 1e-300))
            kbps = len(p) * 8 / dur / 1000.0
            full = es(xa, ya)
            lf = es(x_lp, y_lp)
            print(f"   b{b:5d}  {kbps:6.2f} kbit/s   full {full:6.2f}   LF {lf:6.2f}   "
                  f"drops to {lf - full:+5.2f} if cut   HF-SNR {hsnr:6.2f} dB", flush=True)


if __name__ == "__main__":
    main()
