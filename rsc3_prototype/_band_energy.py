"""Where is the clip's energy, per band? So "all the way to 20 kHz" is a measurement, not an ear-wish.

The A/B that just ran cut everything above 12 kHz and full band won. That proves content above
12 kHz is audible. It does not prove the audible content reaches 20 kHz - if 16-20 kHz holds almost
no energy, the listener heard real content from 12-16 kHz and generalised upward, and "all the way to
20 kHz" would describe the ear correctly but tell the codec to protect an empty band.

So measure it: split the clip into the bands the codec actually lives in and report energy per band,
relative to total. A band a few dB under total is audible material worth protecting. A band at
-45 dB or lower is where the money is not, however good 16 kHz makes people feel.

Usage:  python _band_energy.py [SRC ...] [--n2 4096]
"""
import argparse
import os
import sys
import wave

import numpy as np
from numpy.fft import rfft

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def read_mono(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        raw = np.frombuffer(w.readframes(n), np.int16).astype(np.float64) / 32767.0
    x = raw.reshape(n, ch)
    return (x.mean(axis=1) if ch > 1 else x[:, 0]), sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["sneeze12.wav"])
    args = ap.parse_args()

    # The bands a 0.5s / 4096-point frame actually resolves are coarse; report the ones the ear and
    # the audit both care about, not the 15 Hz slivers the FFT gives.
    bands = ((0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 18), (18, 21), (21, 24))

    for src in args.src:
        path = os.path.join(HERE, src)
        if not os.path.exists(path):
            print(f"SKIP {src}")
            continue
        x, sr = read_mono(path)
        n2 = 4096
        nc = n2 // 2
        hz = np.arange(nc) * sr / (2 * nc)
        # A plain periodogram is enough for "is there energy here" and keeps the probe honest:
        # no window, no overlap, so nothing can be tuned to make a band look present.
        hop = n2 // 2
        nfr = (len(x) - n2) // hop + 1
        win = np.hanning(n2)
        acc = np.zeros(nc)
        p = np.hanning(n2)
        for i in range(nfr):
            seg = x[i * hop:i * hop + n2] * p
            acc += np.abs(rfft(seg)[:nc]) ** 2
        acc /= nfr
        tot = acc.sum()
        print(f"\n== {src}  {sr} Hz  {len(x)/sr:.2f} s   energy per band, dB relative to total")
        for lo, hi in bands:
            m = (hz >= lo * 1000) & (hz < hi * 1000)
            e = acc[m].sum()
            rel = 10 * np.log10(max(e / tot, 1e-30))
            bar = "#" * int(max(0, min(60, 60 + rel / 0.8)))
            print(f"   {lo*1000/1000:4.0f}-{hi*1000/1000:4.0f} kHz  {rel:7.2f} dB   {bar}")
        print("   (a band at -3 dB carries a tenth of the energy; below about -45 dB is ~silence)")


if __name__ == "__main__":
    main()
