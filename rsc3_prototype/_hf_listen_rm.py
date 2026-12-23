"""Re-run the material A/B with the loudness cue removed, so 'better' can only mean 'brighter'.

`_hf_listen.py` measured the two sides of `sneeze12_mat` at -16.83 and -17.00 dBFS, which is a
0.17 dB level difference between them. That is small, and a person who hears "far better" should be
able to say whether it is air or is just the louder side, and this pair cannot answer that question
as built. So match the loudness first and let the only difference be spectral.

Both sides are normalised to the same RMS before being written. That is the whole change: the
band-limited side is no longer quieter than the full side, so a level cue is not available to the
listener. If "full band is brighter" still holds after this, it is HF and not gain.

The mapping is randomised again, on a different seed from the first pair so it is not the same coin
as `mat_a`, and the key is written separately so an earlier listening is not contaminated.

Usage:  python _hf_listen_rm.py [--at 110.75] [--bitrate 24] [--cut 12000]
"""
import argparse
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


def read(path):
    with wave.open(path, "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), np.int16) \
            .astype(np.float64) / 32767.0


def write(path, x, sr):
    wavfile.write(path, sr, np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bitrate", type=float, default=24.0)
    ap.add_argument("--cut", type=float, default=12000.0)
    ap.add_argument("src", nargs="*", default=["sneeze12.wav"])
    args = ap.parse_args()

    rng = random.Random(7)
    for src in args.src:
        wav_path = os.path.join(HERE, src)
        stem = os.path.splitext(os.path.basename(src))[0]
        x = read(wav_path)
        if x.ndim > 1:
            x = x[:, 0]
        sr = 48000

        full = x
        limited = cut(x, sr, args.cut)

        # The material pair tests whether the source has audible HF. The codec pair is what decides
        # whether our own HF contribution does, and that is the question with a lever hanging off
        # it - so generate both, level-matched the same way, on the same coin so a single listen
        # covers the premise and the conclusion.
        rsc3 = os.path.join(OUT, f"{stem}_rm.rsc3")
        dec = os.path.join(OUT, f"{stem}_rm_dec.wav")
        nbytes = None
        if src == "sneeze12.wav" or os.path.exists(os.path.join(HERE, "rsc3_encode.py")):
            try:
                subprocess.run([PY, os.path.join(HERE, "rsc3_encode.py"), wav_path, "-o", rsc3,
                                "--bitrate", str(args.bitrate), "--no-ms"],
                               check=True, capture_output=True)
                subprocess.run([PY, os.path.join(HERE, "rsc3_decode.py"), rsc3, "-o", dec],
                               check=True, capture_output=True)
                nbytes = os.path.getsize(rsc3)
            except subprocess.CalledProcessError:
                nbytes = None
            y = read(dec)
            if y.ndim > 1:
                y = y[:, 0]
        else:
            y = full

        def pair(path_a, path_b, a, b, tag, key):
            a = a / max(float(np.sqrt(np.mean(a * a))), 1e-300)
            b = b / max(float(np.sqrt(np.mean(b * b))), 1e-300)
            flip = rng.random() < 0.5
            f, s = (a, b) if flip else (b, a)
            write(os.path.join(OUT, f"{stem}_{tag}_a.wav"), f, sr)
            write(os.path.join(OUT, f"{stem}_{tag}_b.wav"), s, sr)
            key.append((stem, tag, flip))
            return flip

        key = []
        pair(os.path.join(OUT, f"{stem}_mat_rm_a.wav"),
             os.path.join(OUT, f"{stem}_mat_rm_b.wav"), full, limited, "mat_rm", key)
        if y is not full:
            pair(os.path.join(OUT, f"{stem}_dec_rm_a.wav"),
                 os.path.join(OUT, f"{stem}_dec_rm_b.wav"), y, cut(y, sr, args.cut), "dec_rm", key)

        with open(os.path.join(OUT, "KEY_rm.txt"), "w") as k:
            k.write(f"cut {args.cut:.0f} Hz, seed 7, both sides loudness-matched per pair.\n")
            if nbytes:
                k.write(f"decoded arm is {nbytes:,} bytes, rate identical to the source clip.\n")
            k.write("\n")
            for stem_, tag, flip in key:
                k.write(f"{stem_}_{tag:<8} band-limited is {'A' if not flip else 'B'}\n")
        print(f"{stem}: loudness-matched pairs written, key in KEY_rm.txt")
        if nbytes:
            kbit = nbytes * 8.0 / (len(y) / sr) / 1000.0
            print(f"   decoded arm {nbytes:,} bytes = {kbit:.1f} kbit/s; its two files differ "
                  f"only by a post-filter, so rate is matched by construction")
        print(f"   if 'full band' still wins after this, it is spectrum and not gain")


if __name__ == "__main__":
    main()
