"""erb_ceiling.py - what caps the ES-vs-rate curve, in bins rather than bands.

Every layout saturates: more bits, the same ES. Two things do that, and only one of them is a
band problem. A bin the quantiser zeroes contributes its own power, and depth does not buy that
off - only a scale closer to the bin does. A bin that survives as a mantissa contributes
step^2, which depth does buy off. This prints the split so the layout argument stops being
about which shape the grid has and starts being about which bins the grid can reach.
"""
from __future__ import annotations
import argparse
import os
import sys
import wave
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsc3_codec as r3
import _erb_band_probe as P

N2 = 4096


def run(path, secs, layouts, budgets):
    wf = wave.open(path, "rb")
    sr = wf.getframerate()
    n = min(wf.getnframes(), int(secs * sr))
    x = np.frombuffer(wf.readframes(n), np.int16).astype(np.float64) / 32768.0
    x = x.reshape(-1, wf.getnchannels())[:, 0]
    wf.close()
    A = r3.amplitude(r3.analyse(x, N2)[0], N2)
    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    thr = r3.threshold_dbfs(A_db, sr, A.shape[1], psycho=True)
    sig = float((A ** 2).sum())
    print(f"\n{path}  {sr} Hz  {A.shape[0]} frames   signal {10 * np.log10(sig):6.1f} dBFS")
    print(f"   {'layout':12s} {'bud':>5} {'b/f':>7} {'ES':>7} "
          f"{'zeroed bins: err':>17} {'mant err':>9} {'reach':>7} {'bits':>7}")
    for lab, e in layouts:
        w = np.diff(e)
        for budget in budgets:
            cb = np.clip(r3.allocate(A, sr, budget, A_db=A_db, thr=thr, edges=e), 0, 16)
            bb = np.stack([cb[:, int(e[j]):int(e[j + 1])].max(axis=1)
                           for j in range(len(e) - 1)], axis=1)
            E, rec, nz = P.quantise_ragged(A, e, bb)
            B = np.repeat(bb, w, axis=1)
            err = (A - rec) ** 2
            dead = (B <= 0)
            err_dead = float(err[dead].sum()) / sig
            err_live = float(err[~dead].sum()) / sig
            # reach: how far below its band's scale a zeroed bin sits. A bin more than 6 planes
            # below the scale cannot be represented at all, so this says whether the plateau is
            # "not enough bits" or "the scale is too far above the bin".
            peak = np.repeat(np.stack([np.abs(A[:, int(e[j]):int(e[j + 1])]).max(axis=1)
                                       for j in range(len(e) - 1)], axis=1), w, axis=1)
            gap_db = 20 * np.log10(np.maximum(np.abs(A), 1e-30) / np.maximum(peak, 1e-300))
            dead_gap = float(gap_db[dead].mean()) if dead.any() else 0.0
            bits = P.frame_bits_ragged(A, e, bb, E, nz)[0] / A.shape[0]
            print(f"   {lab:12s} {budget:5d} {bits:7.1f} "
                  f"{10 * np.log10(sig / max(err.sum(), 1e-300)):7.2f} "
                  f"{10 * np.log10(max(err_dead, 1e-300)):9.1f} dB ({100 * err_dead / max(err_dead + err_live, 1e-300):4.1f}%)"
                  f" {10 * np.log10(max(err_live, 1e-300)):9.1f} {dead_gap:7.1f} {float(B[B > 0].mean()) if (B > 0).any() else 0:7.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default="cat.wav")
    ap.add_argument("--secs", type=float, default=15.0)
    ap.add_argument("--budgets", default="256,1024,4096")
    ap.add_argument("--dz", default="3")
    a = ap.parse_args()
    nc = N2 // 2
    L = [("uniform16", P.uniform_edges(nc, 16)), ("uniform32", P.uniform_edges(nc, 32)),
         ("uniform64", P.uniform_edges(nc, 64)), ("uniform128", P.uniform_edges(nc, 128)),
         ("erb_dz3.0", P.erb_edges(nc, 48000, dz=float(a.dz), maxw=64, minw=2))]
    run(a.file, a.secs, L, [int(t) for t in a.budgets.split(",") if t.strip()])
