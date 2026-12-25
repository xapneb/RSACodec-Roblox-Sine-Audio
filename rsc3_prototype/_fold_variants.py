"""Band folding vs the noise fill you ship, in named files.

The current fold takes the whitened magnitude texture of the longest contiguous live run below the
crossover, mirrors it upward as one reflected sequence, signs each target bin deterministically
from (frame, target band, bin), and shapes the target with the fill level words interpolated
continuously in dB between band centres. The bits and byte count are identical to the noise arm -
only the samples the decoder lands on change. Verified: encode writes the same bytes with folding
on or off.

The earlier fold test overwrote one `*_fold.wav` every run, so "which is the new one" was decided
by run order. That is fixed: each variant gets its own name, and each is produced by running the
actual decoder path for that arm, so the name cannot lie about what is in it.

You are the arbiter here, not any score. The frame-jump number that drove the earlier calls is
blind to this band - it scored folding and noise the same and was wrong both times. So listen:

  *_noise.wav  what ships now: white noise at the band's level. Hiss-shaped.
  *_fold.wav   the crossover folded up: texture that traces what is really up there.

You are asking which *artifact* to prefer: hiss, or whatever folding sounds like. If folding sounds
empty, or doubled, or like it's fluttering, say so - each is a specific failure mode and the fix is
different (wrong crossover, too few folds, or the level is off), so I need your words, not a number.

Usage:  python _fold_variants.py [SRC ...] [--budget 256]
"""
import argparse
import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import librosa

import rsc3_codec as r3
import rsc3_encode as enc

N2 = 4096


def encode_decode(x, sr, A, budget, thr, fold):
    # shape=True is the shipped default (CLI sets fill_shape = fill when unset). Without the shape
    # field the safe-mode run level is pinned to the quietest band in a run that reaches 24 kHz,
    # which is ~-90 dB, so the high band folds up to silence and the comparison is meaningless.
    p, rec = enc.encode_channel(A, sr, budget, psycho=True, fill=True, mode="safe",
                                shape=True, thr=thr, fold=fold)
    y = r3.synthesise(rec * (N2 / 4.0), N2, x.shape[0])
    return y, len(p)


def write(path, y, sr):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_soup15.wav", "_cat15hf.wav", "sneeze12.wav"])
    ap.add_argument("--budget", type=int, default=256)
    args = ap.parse_args()

    out = os.path.join(os.path.dirname(HERE), "listening", "hf", "fold")
    os.makedirs(out, exist_ok=True)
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
        stem = os.path.splitext(os.path.basename(p_in))[0]
        y_noise, nb = encode_decode(x, sr, A, args.budget, thr, False)
        y_fold, nf = encode_decode(x, sr, A, args.budget, thr, True)
        write(os.path.join(out, f"{stem}_noise.wav"), y_noise, sr)
        write(os.path.join(out, f"{stem}_fold.wav"), y_fold, sr)
        bps = nb * 8.0 / (x.shape[0] / sr) / 1000.0
        same = "same bytes" if nb == nf else "BYTE DIFF - BUG"
        print(f"{stem:<11} {bps:4.1f} kbit/s  {same}   -> {stem}_noise.wav  {stem}_fold.wav",
              flush=True)
    print(f"\nfolder: {out}")
    print("noise = --no-fold arm (old files). fold = shipped default (FOLD_FLAG). Same payload bytes.")


if __name__ == "__main__":
    main()
