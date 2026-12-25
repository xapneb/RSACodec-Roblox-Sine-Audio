"""Kill the dead-band fill pop with a transmitted envelope, not new bits.

The pop is not the fold (fold measures and sounds identical to noise - see _fold_ab). It is the
fill level word flickering a dead band between "filled" and "silent" at frame rate, so the high
band turns on and off ~98 times a second and you hear that as popping. The proof it is the level
and not the content: on _cat15hf the *original* HF envelope jumps 1.8 dB per frame, but the codec
jumps 6.2 dB - the codec is adding modulation the source does not have.

The fill level is a transmitted 6-bit word. The decoder reads it and applies `run_tilt`; it keeps
no state. That means the hysteresis rule that made band folding a non-starter does not bind here:
we are free to pick *which* value goes in the same word, including one smoothed across frames,
because the decoder only ever sees what we send. So this applies a fast-attack / slow-release
envelope to the fill ceiling on the encoder side, before it is quantised and written, and writes
the result into the identical field. Same bits, same byte count, smoother sound.

Ruler: median and p95 of the per-frame jump in the decoded high-band envelope. Original = the
floor (what an ideal codec could not beat), noise/no-smooth = what ships. If smoothing drives the
codec number down toward the original, that is the pop, measured.

Usage:  python _fill_smooth.py [SRC ...] [--budget 256]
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


def jumps(e):
    d = np.abs(np.diff(20.0 * np.log10(e + 1e-12)))
    return np.median(d), np.percentile(d, 95)


def make_smooth(atk, rel):
    """(attack frames, release frames) envelope follower as a wrapper on band_fill_level.

    A maximum over a window is an attack-hold: the level cannot rise instantly... it is a running
    max on the rising edge and an exponential decay on the falling edge, which is what a release
    means. Both directions stay a function of the analysis the encoder has, so the decoder needs
    nothing new.
    """
    def wrap(A_band, W=None):
        cap = _orig_band_fill_level(A_band, W=W)
        # Attack: a forward running max over `atk` frames, so the level reaches the truth on the
        # rising edge within `atk` frames and never lags a transient.
        k = max(int(atk), 1)
        run = cap.copy()
        for s in range(1, k):
            run = np.maximum(run, np.roll(cap, -s, axis=0))
        # Release: one-pole decay in linear amplitude over `rel` frames, taken as the larger of the
        # current value and the decaying previous, so it rises fast and falls slow. dB domain is a
        # red herring - a constant-time release is what a real envelope follower does, so it is done
        # linearly. The whole thing is a function of the analysis the encoder holds; nothing here is
        # read back from the decoder, so no state and no bits change.
        beta = np.exp(-1.0 / max(rel, 1e-3))
        lin = 10.0 ** (run / 10.0)
        out = np.empty_like(lin)
        prev = None
        for f in range(lin.shape[0]):
            prev = lin[f] if prev is None else np.maximum(lin[f], prev * beta)
            out[f] = prev
        return 10.0 * np.log10(np.maximum(out, 10 ** (st.FILL_FLOOR / 10.0)))
    return wrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav", "_soup15.wav"])
    ap.add_argument("--budget", type=int, default=256)
    args = ap.parse_args()

    arms = [("ship", None), ("hold k=3 rel=4", (3, 4)), ("hold k=2 rel=6", (2, 6)),
            ("hold k=1 rel=8", (1, 8)), ("hold k=1 rel=16", (1, 16))]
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
        print(f"\n== {os.path.basename(path)}   original HF jump "
              f"median {jumps(e_o)[0]:.2f} p95 {jumps(e_o)[1]:.1f} dB")
        global _orig_band_fill_level
        _orig_band_fill_level = st.band_fill_level
        for tag, cfg in arms:
            if cfg is None:
                st.band_fill_level = _orig_band_fill_level
            else:
                st.band_fill_level = make_smooth(cfg[0], cfg[1])
            p, rec = enc.encode_channel(A, sr, args.budget, psycho=True, fill=True, mode="safe",
                                        thr=thr)
            y = r3.synthesise(rec * (N2 / 4.0), N2, x.shape[0])
            st.band_fill_level = _orig_band_fill_level
            m, p95 = jumps(hf_env(y, sr))
            bps = len(p) * 8.0 / (x.shape[0] / sr) / 1000.0
            print(f"   {tag:14s}  HF jump median {m:5.2f}  p95 {p95:5.1f} dB   {bps:.1f} kbit/s",
                  flush=True)


if __name__ == "__main__":
    main()
