"""erb_mantfield.py - is a per-bin mantissa width worth its own side info?

The model charges every live bin the band's depth, which looks like free money when the mean
width is half of it. But the decoder does not know the width, so buying it costs bits, and the
question is only ever: how much of the savings survives the coding. This measures the ideal
against the fields that could go in `write_frame` without inventing arithmetic coding, so the
decision is made on what is spendable.
"""
from __future__ import annotations
import os
import sys
import wave
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsc3_codec as r3
import rsc3_stream as st
import _erb_band_probe as P

N2 = 4096


def widths_of(A, edges, b_band):
    return P.per_bin_widths(A, edges, b_band)


def variants(A, edges, b_band, nz_band, W):
    """(now, ideal, rice1, rice2) bit totals for one clip's mantissa field.

    now    - the shipping field: per live bin, gap, sign, and the band's depth in bits.
    ideal  - per live bin, gap, sign, and that bin's own width. Side info free, so it is the
             ceiling, not a design.
    rice1/ - per live bin, gap, sign, a Rice code for (width - 1), and the width - 1 bits under
    rice2  the implied leading one. This is the design under test: the side info is the Rice code.

    So `now` per live bin is gb + 1 + b, and the designs are gb + 1 + (w or code + w - 1).
    """
    nfr, nb = b_band.shape
    ws = np.diff(edges)
    gbs = np.maximum(np.ceil(np.log2(np.maximum(ws - 1, 1))).astype(np.int64), 1)
    cbs = np.maximum(np.ceil(np.log2(ws + 1)).astype(np.int64), 1)
    now = ideal = r1 = r2 = 0
    for f in range(nfr):
        b = b_band[f]
        live = b > 0
        if not live.any():
            continue
        b1 = np.maximum(b, 1)
        nz = nz_band[f]
        base = int((1 + np.where(live, cbs + nz * (gbs + 1), 0)).sum())
        now += base + int(np.where(live, nz * b1, 0).sum())
        wlive = W[f][W[f] > 0]
        n_live = wlive.size
        if not n_live:
            continue
        ideal += base + int(wlive.sum())
        zz = st.zz_vec(wlive - 1)
        _, d1 = st.rice_fields(zz, 1)
        _, d2 = st.rice_fields(zz, 2)
        r1 += base + int(d1.sum()) + int(wlive.sum()) - n_live
        r2 += base + int(d2.sum()) + int(wlive.sum()) - n_live
    return now, ideal, r1, r2, 0


def main():
    f = sys.argv[1] if len(sys.argv) > 1 else "cat.wav"
    wf = wave.open(f, "rb")
    sr = wf.getframerate()
    n = min(wf.getnframes(), int((float(sys.argv[2]) if len(sys.argv) > 2 else 15.0) * sr))
    x = np.frombuffer(wf.readframes(n), np.int16).astype(np.float64) / 32768.0
    x = x.reshape(-1, wf.getnchannels())[:, 0]
    wf.close()
    A = r3.amplitude(r3.analyse(x, N2)[0], N2)
    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    thr = r3.threshold_dbfs(A_db, sr, A.shape[1], psycho=True)
    print(f"\n{f}  {A.shape[0]} frames   (mantissa field only)")
    print(f"   {'layout':10s} {'bud':>5} {'now b/f':>8} {'ideal':>8} {'save':>6} "
          f"{'rice k1':>8} {'save':>6} {'rice k2':>8} {'save':>6} {'wmean/b':>9}")
    for lab, e in (("uniform32", P.uniform_edges(N2 // 2, 32)),
                   ("uniform64", P.uniform_edges(N2 // 2, 64)),
                   ("erb_dz3", P.erb_edges(N2 // 2, sr, dz=3.0, maxw=64, minw=2))):
        for budget in (256, 1024, 4096):
            cb = np.clip(r3.allocate(A, sr, budget, A_db=A_db, thr=thr, edges=e), 0, 16)
            bb = np.stack([cb[:, int(e[j]):int(e[j + 1])].max(axis=1)
                           for j in range(len(e) - 1)], axis=1)
            E, rec, nz = P.quantise_ragged(A, e, bb)
            W = widths_of(A, e, bb)
            now, ideal, r1, r2, _ = variants(A, e, bb, nz, W)
            nfr = A.shape[0]
            wm = float(W[W > 0].mean()) if (W > 0).any() else 0.0
            bm = float(bb[bb > 0].mean()) if (bb > 0).any() else 0.0
            print(f"   {lab:10s} {budget:5d} {now / nfr:8.1f} {ideal / nfr:8.1f} "
                  f"{100 * (1 - ideal / now):5.1f}% {r1 / nfr:8.1f} {100 * (1 - r1 / now):5.1f}% "
                  f"{r2 / nfr:8.1f} {100 * (1 - r2 / now):5.1f}% {wm:5.2f}/{bm:.2f}")


if __name__ == "__main__":
    main()
