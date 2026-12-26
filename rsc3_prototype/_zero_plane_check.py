"""A frame with no planes: silence, or the fill?

`write_frame`'s own comment is that a band with b = 0 decodes to silence, and its scalefactor is
therefore not worth sending. With the shipped flags on, the dead bands are not left alone: the fill
draws noise at the band's level, the shape words paint the block, and fold can carry content up from
below the crossover. So "that frame has zero planes" and "that frame is silent" are probably not the
same sentence, and the reservoir's cost may be a lot smaller than the plane count suggests.

This writes the file that says nothing on purpose: every frame, every band, zero planes. If it still
has an ES, the fill is what is left, and a zero-plane frame is a *noise* frame rather than a hole in
the audio. Then the same file with one plane everywhere, for the difference that is actually paid.

Run: python _zero_plane_check.py
Env: FIX="_soup15.wav" BR="12" DUR=15
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import librosa

import rsc3_codec as r3
import rsc3_encode as enc
import rsc3_stream as st

N2 = 4096
HOP = N2 // 2


def frame_es(y, x, nfr):
    out = np.full(nfr, np.nan)
    for f in range(nfr):
        a, b = f * HOP, min((f + 1) * HOP, x.size)
        if b <= a:
            continue
        p = float(np.mean(x[a:b] ** 2))
        if p <= 1e-24:
            continue
        out[f] = 10.0 * math.log10(p / max(float(np.mean((y[a:b] - x[a:b]) ** 2)), 1e-300))
    return out


def main():
    p = os.path.join(HERE, os.environ.get("FIX", "_soup15.wav"))
    kbps = float(os.environ.get("BR", "12"))
    x, sr = librosa.load(p, sr=48000, mono=True, duration=float(os.environ.get("DUR", "15")))
    x = np.ascontiguousarray(x, np.float64)
    target = kbps * 1000.0 / (sr / HOP)
    enc.WIDTH = enc.auto_width(target)
    r3.BAND_WIDTH = enc.WIDTH
    enc.geometry(N2, sr, enc.WIDTH, erb=False)
    A = r3.amplitude(r3.analyse(x, N2)[0], N2)
    nfr, nc = A.shape
    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    thr = r3.threshold_dbfs(A_db, sr, nc, psycho=True)
    print(f"== {os.path.basename(p)}  {nfr} frames  {nc} coefficients  width {enc.WIDTH}",
          flush=True)
    for planes, fill, shape, fold in ((0, True, True, True), (1, True, True, True),
                                      (0, True, True, False), (0, True, False, False),
                                      (0, False, False, False)):
        j = np.full(nfr, planes, np.int64)
        payload, recon = enc.encode_channel(A, sr, j, psycho=True, fill=fill, mode="safe",
                                            shape=shape, build_recon=True, A_db=A_db, thr=thr,
                                            fold=fold)
        y = r3.synthesise(np.asarray(recon, np.float64) * (N2 / 4.0), N2, x.size)
        lo = 3 * N2
        err = float(np.mean((y[lo:-N2] - x[lo:-N2]) ** 2))
        es = 10.0 * math.log10(float(np.mean(x[lo:-N2] ** 2)) / max(err, 1e-300))
        fe = frame_es(y, x, nfr)
        print(f"   planes {planes}  fill {'on ' if fill else 'off'}  shape {'on ' if shape else 'off'}"
              f"  fold {'on ' if fold else 'off'}   payload {len(payload):9,d} B   "
              f"{8 * len(payload) / (x.size / sr) / 1e3:6.2f} kbit/s   file ES {es:6.2f} dB   "
              f"frame p1/p50/p99 {np.nanpercentile(fe, [1, 50, 99]).round(1)}   "
              f"output peak {20 * math.log10(max(float(np.max(np.abs(y))), 1e-12)):+.1f} dBFS",
              flush=True)


if __name__ == "__main__":
    main()
