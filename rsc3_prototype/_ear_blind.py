"""
Where EAR says "clean" and the file lost something audible.

The score's `active` gate is a cam living 60 dB under the *file's* peak, and `_excess`
saturates a miss at CAP_DB. Both were written so one empty cam could not outvote the
rest of the ear. Together they make the top of the spectrum invisible on any file with a
loud transient: the cam is never live, and a hole there is never counted.

This prints, on one file, what the gate actually keeps, and then scores three holes the
gate refuses to see:

  cliff     a hard wall at 12 kHz, everything above it gone
  hf-deep   the same region pushed 90 dB down instead of deleted
  hf-shall  the same region pushed 40 dB down, which is what the cap should read as

If `cliff` and `hf-deep` and `hf-shall` score within a few tenths of each other, the
score is not measuring a hole, it is measuring the cap. If `cliff` scores clean, the gate
is the blind spot and the cap is not even the problem.

Usage:  python _ear_blind.py SRC [--wall 12000] [--fmin 8000]
"""
import argparse
import os
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rsc3_ear as ear

NFFT = 8192


def load_mono(path):
    sr, d = wavfile.read(path)
    d = np.asarray(d)
    if d.dtype == np.int16:
        d = d.astype(np.float64) / 32768.0
    elif d.dtype == np.int32:
        d = d.astype(np.float64) / 2147483648.0
    elif d.dtype != np.float64:
        d = np.asarray(d, np.float64)
    if d.ndim > 1:
        d = d[:, 0]
    return np.ascontiguousarray(d), int(sr)


def lowpass(x, sr, fc):
    """Zero-phase brick-ish wall, so what changes is the region and nothing else."""
    sos = butter(10, min(fc / (sr / 2.0), 0.999), "low", output="sos")
    return sosfiltfilt(sos, x, axis=0)


def hf_scale(x, sr, fmin, depth_db):
    """Scale everything at or above fmin by depth_db, leaving the rest untouched."""
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(n)))
    spec = np.fft.rfft(x, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    spec[f >= fmin] *= 10.0 ** (-depth_db / 20.0)
    return np.fft.irfft(spec, nfft)[:n]


def cam_map(sr):
    nfft = ear._nfft(sr)
    idx, nband = ear._bin_bands(sr, nfft)
    k = np.arange(1, nfft // 2 + 1, dtype=np.float64)
    hz = k * (sr / float(nfft))
    return idx, nband, np.bincount(idx, minlength=nband).astype(bool), hz


def gate_report(x, sr, fmin):
    """Which cams above fmin survive the gate, and by how much."""
    nfft = ear._nfft(sr)
    hop = nfft // 4
    window = ear._hann(nfft)
    idx, nband, has, _ = cam_map(sr)
    e, _, counts, own = ear._stft_power(x, nfft, hop, window, idx, nband)
    peak = float(e.max())
    keep = peak * 10.0 ** (-ear.ACTIVE_DB / 10.0)
    db = 10.0 * np.log10(np.maximum(e, 1e-30))
    print(f"  cam   kHz    mean dB   peak dB   live frames   share   kept by gate")
    live_tot = np.zeros(nband, np.int64)
    for c in range(nband):
        if not has[c]:
            continue
        f_hz = float(ear._hz(c))  # cam c's centre; inverting floor() is only a rounding choice
        if f_hz < fmin:
            continue
        lvl = db[:, c]
        live = int((e[:, c] > keep).sum())
        live_tot[c] = live
        print(f"  {c:3d}  {f_hz / 1e3:6.2f}  {lvl.mean():8.1f}  {lvl.max():8.1f}"
              f"   {live:7d}     {live / e.shape[1]:5.2f}    "
              f"{'yes' if live else 'NO  <-- invisible'}")
    return live_tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--wall", type=float, default=12000.0)
    ap.add_argument("--fmin", type=float, default=8000.0)
    a = ap.parse_args()

    x, sr = load_mono(os.path.join(HERE, a.src) if not os.path.isabs(a.src) else a.src)
    print(f"{a.src}  {sr} Hz  {len(x) / sr:.2f} s  mono")
    print(f"\nwhat the gate keeps above {a.fmin / 1e3:.0f} kHz "
          f"(ACTIVE_DB {ear.ACTIVE_DB} under the file peak):")
    gate_report(x, sr, a.fmin)

    cliff = lowpass(x, sr, a.wall)
    deep = hf_scale(x, sr, a.wall, 90.0)
    shall = hf_scale(x, sr, a.wall, 40.0)
    print(f"\narms scored against the source (all one channel, nothing else touched):")
    print("  arm           EAR      miss    over   worst    depth   cams   frames")
    for name, y in (("source", x), ("cliff", cliff), ("hf-deep", deep), ("hf-shall", shall)):
        r = ear.score_mono(x, y, sr)
        print(f"  {name:10s}  {r['ear']:7.2f} {r['miss']:8.2f} {r['over']:7.2f} "
              f"{r['worst']:7.1f} {r['depth']:8.1f}  {r['cams']:6d}  {r['frames']:6d}")

    # The cap on its own: the same hole, four depths, nothing else moving.
    print(f"\ncap saturating: same region, four depths, CAP_DB {ear.CAP_DB}")
    print("  depth dB     EAR     miss    worst   depth   maxdepth")
    for depth in (30.0, 40.0, 60.0, 90.0, 120.0):
        y = hf_scale(x, sr, a.wall, depth)
        r = ear.score_mono(x, y, sr)
        print(f"  {depth:6.0f}   {r['ear']:7.2f} {r['miss']:7.2f} {r['worst']:7.1f}"
              f" {r['depth']:7.1f} {r['maxdepth']:9.1f}")


if __name__ == "__main__":
    main()
