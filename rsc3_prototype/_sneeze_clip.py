"""Cut the sneeze down to the one second where it is actually bright, and run the A/B there.

The full `sneeze.wav` is 135 s and reads 0.39% HF globally - not brighter than the fixtures that
already made this test a null. That average is the bug, not the finding: the file is mostly quiet
room and the brightness is one transient. Searched by 50 ms window, the region 110.6-111.2 s runs
about -11.6 dB of HF relative to total energy, roughly 7% of it and eighteen times the file
average. That is the part with content in it, so that is the clip this test belongs on.

The clip is written as its own source so every later number - encode, decode, the ES ruler - can be
regenerated from it rather than from a hand-picked snippet. It is a crop of `sneeze.wav`, no
resampling, no filtering, so it is the same samples that were in the original over that span.

Usage:  python _sneeze_clip.py [--at 110.6] [--span 1.2]
"""
import argparse
import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--at", type=float, default=110.6, help="start of the clip in seconds")
    ap.add_argument("--span", type=float, default=1.2)
    args = ap.parse_args()

    src = os.path.join(HERE, "sneeze.wav")
    with wave.open(src, "rb") as w:
        sr, n = w.getframerate(), w.getnframes()
        ch = w.getnchannels()
        raw = np.frombuffer(w.readframes(n), np.int16).astype(np.float64) / 32767.0
    x = raw.reshape(n, ch)[:, 0]

    a = int(args.at * sr)
    b = min(int((args.at + args.span) * sr), n)
    clip = x[a:b]
    out = os.path.join(HERE, "sneeze12.wav")
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.clip(np.round(clip * 32767.0), -32768, 32767).astype(np.int16).tobytes())

    # Report it against the same split used everywhere else, so the clip is not being picked for
    # luck: this is the number that makes the A/B meaningful or a null.
    from scipy.signal import butter, sosfiltfilt
    hf = clip - sosfiltfilt(butter(8, 12000 / (sr / 2), btype="low", output="sos"), clip)
    frac = float(np.mean(hf * hf)) / max(float(np.mean(clip * clip)), 1e-30)
    print(f"{os.path.basename(out)}   {clip.shape[0] / sr:.2f} s   {sr} Hz   "
          f"rms {20 * np.log10(np.sqrt(np.mean(clip ** 2)) + 1e-12):6.2f} dBFS")
    print(f"   >12 kHz is {10 * np.log10(max(frac, 1e-30)):6.2f} dB rel to total   "
          f"= {100 * frac:5.2f}% of energy   "
          f"(the whole file was 0.39%, so this clip is {frac / 0.0039:.1f}x brighter per sample)")
    print(f"   if that fraction is a few percent, the A/B can fire; near zero, it is a null again")


if __name__ == "__main__":
    main()
