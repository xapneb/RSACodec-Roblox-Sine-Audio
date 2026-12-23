"""Build the blind A/B that settles the high band: two files, same bytes, one decision made by ear.

ES said the high band could be deleted for free. ES is also, by construction, blind to that band -
12 kHz and up is 0.13 to 0.4% of this material's energy, so a full-band error ratio cannot register
what happens there. That number is therefore not evidence about audibility, and it was treated as
though it were. This builds the thing that is: files for a person to listen to.

Two comparisons, because two questions were being conflated:

  material   x  vs  lowpass(x, 12 kHz)
             Is there anything to hear above the cut *in the source*? If no listener can tell these
             apart, the codec has nothing to gain or lose up there and every decision about the
             region is decoration.

  codec      y  vs  lowpass(y, 12 kHz)
             y is the decode of a real file, produced by the real CLI round trip. The second is the
             same signal with the high band filtered off the output. Nothing about the encoding,
             budget, or byte count changes, so rate is matched by construction and not by a ladder
             or a padding arm. If a listener can tell them apart, our high band is doing work and
             spending there is justified. If they cannot, it is not, and the ES result was right for
             the wrong reason.

A post-filter is not a codec arm and is not being presented as one. It changes no field, no bit and
no byte - it only answers "is this component audible", which is the one question the metric could
not ask.

The pairs are named _a and _b and the mapping is randomised per pair from a seeded shuffle, so the
generator cannot bias the listener and the key is written next to the files rather than in the names.

Usage:  python _hf_listen.py [--bitrate 24] [--cut 12000] [SRC ...]
"""
import argparse
import math
import os
import random
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

OUT = os.path.join(os.path.dirname(HERE), "listening", "hf")
PY = sys.executable


def cut(x, sr, hz, order=8):
    sos = butter(order, hz / (sr / 2.0), btype="low", output="sos")
    return sosfiltfilt(sos, x, axis=0)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)) + 1e-12)


def write(path, x, sr):
    wavfile.write(path, sr, np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16))


def read(path):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        buf = wf.readframes(n)
    x = np.frombuffer(buf, np.int16).astype(np.float64) / 32767.0
    return x.reshape(n, -1), sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bitrate", type=float, default=24.0,
                    help="the ship rate; the A/B is read there and nowhere else")
    ap.add_argument("--cut", type=float, default=12000.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav", "_soup15.wav"])
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(OUT, exist_ok=True)
    key = []
    for src in args.src:
        wav_path = os.path.join(HERE, src)
        if not os.path.exists(wav_path):
            print(f"SKIP {src} (not in this checkout)")
            continue
        stem = os.path.splitext(os.path.basename(src))[0]
        x, sr = read(wav_path)
        x = x[:, 0] if x.ndim > 1 else x

        rsc3 = os.path.join(OUT, f"{stem}.rsc3")
        dec = os.path.join(OUT, f"{stem}_dec.wav")
        subprocess.run([PY, os.path.join(HERE, "rsc3_encode.py"), wav_path, "-o", rsc3,
                        "--bitrate", str(args.bitrate), "--no-ms"],
                       check=True, capture_output=True)
        subprocess.run([PY, os.path.join(HERE, "rsc3_decode.py"), rsc3, "-o", dec],
                       check=True, capture_output=True)
        y, _ = read(dec)
        y = y[:, 0] if y.ndim > 1 else y
        nbytes = os.path.getsize(rsc3)
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        kbps = nbytes * 8.0 / (n / sr) / 1000.0

        for tag, a, b in (("mat", x, cut(x, sr, args.cut)),
                          ("dec", y, cut(y, sr, args.cut))):
            flip = rng.random() < 0.5
            f, s = (a, b) if flip else (b, a)
            write(os.path.join(OUT, f"{stem}_{tag}_a.wav"), f, sr)
            write(os.path.join(OUT, f"{stem}_{tag}_b.wav"), s, sr)
            key.append((f"{stem}_{tag}", "cut" if flip is False else "full",
                        rms(f), rms(s)))
            print(f"{stem:<10} {tag}  A/B randomised   "
                  f"A rms {20 * math.log10(rms(f) + 1e-12):6.2f} dBFS   "
                  f"B rms {20 * math.log10(rms(s) + 1e-12):6.2f} dBFS   "
                  f"spread {20 * math.log10((rms(f) + 1e-12) / (rms(s) + 1e-12)):+5.2f} dB",
                  flush=True)

        print(f"   {stem}: {nbytes:,} bytes  = {kbps:.2f} kbit/s   cut {args.cut / 1000:.0f} kHz   "
              f"the two decode files are byte-count identical because only a post-filter separates "
              f"them", flush=True)

    with open(os.path.join(OUT, "KEY.txt"), "w") as f:
        f.write(f"cut = {args.cut:.0f} Hz, bitrate target {args.bitrate} kbit/s, seed {args.seed}\n")
        f.write("which of A/B is the band-limited one. Open this only after deciding.\n\n")
        for name, which, ra, rb in key:
            f.write(f"{name:<14} band-limited is "
                    f"{'A' if which == 'cut' else 'B'}   "
                    f"rms A {20 * math.log10(ra + 1e-12):6.2f}   "
                    f"rms B {20 * math.log10(rb + 1e-12):6.2f}\n")
    print(f"\nfiles in {OUT}   key is KEY.txt, do not open it first")


if __name__ == "__main__":
    main()
