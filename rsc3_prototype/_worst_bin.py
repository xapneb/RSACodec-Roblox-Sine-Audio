"""
Which bin is the "+64.8 dB" in the fill audit, and what was true about it.

fill_audit reports a worst overshoot that is identical across arms and files, which is
either one very stubborn band or one very boring constant. This prints the offender: the
frame, the band, the bin's own level, the level the decoder was handed, and the threshold
it went over, for the worst bins in the file.

A number that does not move between a flat run word and a per-block shape word is a
strong hint that the two arms agree somewhere, and that is where to look.

Usage:  python _worst_bin.py SRC [--rate 24] [--arm shape] [--band-width 32] [--top 8]
"""
import argparse
import os
import sys
import tempfile
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import librosa
import rsc3_codec as r3
import rsc3_stream as st
import fill_audit as fa

SR = 48000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--rate", type=int, default=24)
    ap.add_argument("--arm", default="shape")
    ap.add_argument("--band-width", dest="width", type=int, default=32)
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()

    src = a.src if os.path.isabs(a.src) else os.path.join(HERE, a.src)
    x, _ = librosa.load(src, sr=SR, mono=False)
    x = np.asarray(x, np.float64)
    ch = x if x.ndim == 1 else x[0]

    fd, wav = tempfile.mkstemp(prefix="worst_bin_", suffix=".wav")
    os.close(fd)
    fd, stream = tempfile.mkstemp(prefix="worst_bin_", suffix=".rsc3")
    os.close(fd)
    fd, dec = tempfile.mkstemp(prefix="worst_bin_", suffix=".wav")
    os.close(fd)
    with wave.open(wav, "wb") as wv:
        wv.setnchannels(1)
        wv.setsampwidth(2)
        wv.setframerate(SR)
        wv.writeframes(np.clip(np.round(ch * 32767.0), -32768, 32767).astype("<i2").tobytes())
    extra = {"off": ["--no-fill"],
             "flat": ["--fill", "--fill-mode", "safe", "--no-fill-shape"],
             "mean": ["--fill", "--fill-mode", "mean", "--no-fill-shape"],
             "shape": ["--fill", "--fill-mode", "safe", "--fill-shape"],
             "capped": ["--fill", "--fill-mode", "safe", "--fill-shape", "--capped-patch"]}[a.arm]
    try:
        rec, _ = fa.capture(wav, a.rate, a.width, extra, SR, stream, dec)
    finally:
        for gone in (wav, stream, dec):
            os.unlink(gone)

    nfr = len(rec["frames"])
    if nfr == 0:
        raise SystemExit("the encoder recorded nothing")
    width = rec["frames"][0][3]
    nb = (fa.N2 // 2) // width
    A = r3.amplitude(r3.analyse(ch, fa.N2)[0], fa.N2)[:nfr]
    thr = r3.threshold_dbfs(20.0 * np.log10(np.maximum(np.abs(A), 1e-30)), SR, fa.N2 // 2,
                            psycho=True)[:nfr]
    hz = np.arange(fa.N2 // 2, dtype=np.float64) * (SR / fa.N2)

    hits = []
    for f in range(nfr):
        b = np.asarray(rec["frames"][f][1], np.int64)
        runs = st.dead_runs(b)
        lv = np.full(nb, np.nan)
        if rec["frames"][f][2]:
            st._write_run_levels(lv, runs, rec["frames"][f][2])
        shape = rec["frames"][f][4]
        if shape is not None:
            st._write_shape_levels(lv, np.asarray(shape, np.int64))
        on = ~np.isnan(lv)
        if not on.any():
            continue
        lvl = np.repeat(np.where(on, lv, -200.0), width)
        over = lvl - thr[f]
        lit = np.repeat(on, width)
        idx = np.flatnonzero(lit & (over > fa.EPS))
        if idx.size == 0:
            continue
        for i in idx[np.argsort(over[idx])[-3:]]:
            band = i // width
            hits.append((float(over[i]), f, band, i % width,
                         float(10.0 * np.log10(max(A[f][i] ** 2, 1e-300))),
                         float(lvl[i]), float(thr[f][i]), int(b[band])))
    hits.sort(reverse=True)
    print(f"{a.src}  arm {a.arm}  target {a.rate} kbit/s   {nfr} frames  "
          f"{nb} bands x {width} bins   worst bins that went over their own threshold")
    print("  over dB   frame  band   bin     kHz   own dBFS  plays dBFS   thr dBFS  band dead")
    for over_db, f, band, k, own, plays, t, dead in hits[:a.top]:
        hz_khz = hz[band * width + k] / 1e3
        print(f"  {over_db:7.2f}  {f:6d}  {band:4d}  {k:4d}  {hz_khz:6.2f}"
              f"   {own:8.1f}   {plays:8.1f}   {t:8.1f}     {'yes' if dead <= 0 else 'no'}")
    if not hits:
        print("  nothing went over its threshold in this arm.")


if __name__ == "__main__":
    main()
