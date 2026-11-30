"""
_pack_probe.py - what a pyramid band's bits are actually made of.

The pyramid field is three pieces per live band: a gamma-coded pulse count, a b-bit gain, and
the shape index. Two of those three look like they carry less than they charge for:

  * K is `pvq_k_for_depth(b, width)`, a function of a number the frame already transmits, so the
    gamma code only pays for the bands where the placer stopped early.
  * the gain's top bit is fixed: E = ceil(log2 ||x||), so ||x|| sits in (2**(E-1), 2**E] and
    q = round(||x|| / 2**(E-b)) lands in [2**(b-1), 2**b - 1] after the clamp. A b-bit field
    naming 2**(b-1)+1 values spends one bit saying something the decoder already knows.

This counts, on real files, how many bits those two pieces are, how often the placer's k differs
from the derived K, and whether q ever leaves its interval. Nothing here decides anything; it
reads the records the encoder would write.

  python _pack_probe.py .perf_cache/bench20.wav --bitrate 8 --bitrate 24 --bitrate 64
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rsc3_codec as r3
import rsc3_encode as enc
import rsc3_stream as st


def geometry(bpf):
    """The band width the CLI would have chosen for this frame budget."""
    w = enc.auto_width(bpf)
    enc.WIDTH = w
    r3.BAND_WIDTH = w
    return w


def run(x, sr, nfr, bpf_target, budget=None):
    nch = x.shape[1]
    width = geometry(bpf_target)
    hop = enc.N2 // 2
    A_all = [r3.amplitude(r3.analyse(x[:nfr * hop + enc.N2, c], enc.N2)[0], enc.N2)[:nfr]
             for c in range(nch)]
    ms_all = [None] * nch
    if nch == 2:
        ms_rows = enc.ms_mask(A_all[0], A_all[1])
        if np.any(ms_rows):
            A_all[0], A_all[1] = st.ms_rotate(A_all[0], A_all[1], ms_rows, width)
            ms_all[0] = ms_rows
    prepared = []
    for A in A_all:
        Adb = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
        prepared.append((Adb, r3.threshold_dbfs(Adb, sr, A.shape[1], psycho=True)))
    if budget is None:
        budget = enc.plane_budget_for(A_all, prepared, sr, bpf_target, True, True, "safe",
                                      True, True, ms_all=ms_all)
    nb = st.band_grid(A_all[0].shape[1], width)
    gamma = gain = index = 0
    nb_live = mismatch = qbad = kzero = 0
    depths = []
    field = np.zeros(6, np.int64)
    for ci, (A, (Adb, th)) in enumerate(zip(A_all, prepared)):
        bits = enc.band_bits(A, sr, budget, True, A_db=Adb, thr=th, pvq=True)
        A3 = A.reshape(A.shape[0], nb, width)
        recs, _p, E = st.plan_pvq_frames(A3, st.band_exponents(A3), bits, k_cap=0, synth=False)
        ms = None if ms_all[ci] is None else ms_all[ci][:A.shape[0]]
        field += st.frame_costs(E, bits, np.zeros(A3.shape, np.int64), width,
                                fill_levels=st.run_fill_words_all(st.band_fill_level(A3), bits,
                                                                  "safe"),
                                shape_fields=st.shape_window(
                                    st.band_fill_level(A3), bits,
                                    st.shape_reg(sr, A.shape[1] * 2, width),
                                    st.SHAPE_BLOCK_WIDE),
                                pvq_frames=recs)
        for f in range(A.shape[0]):
            for j, rec in enumerate(recs[f]):
                if rec is None:
                    continue
                q, y = rec
                y = np.asarray(y, np.int64)
                k = max(int(np.abs(y).sum()), 1)
                b = int(bits[f][j])
                K = st.pvq_k_for_depth(b, width, 0)
                ncode = st.pvq_count(width, k)
                ib = (int(ncode) - 1).bit_length() if ncode > 1 else 0
                gamma += 2 * (k.bit_length() - 1) + 1
                gain += b
                index += ib
                mismatch += int(k != K)
                kzero += int(int(np.abs(y).sum()) == 0)
                half = 1 << (b - 1)
                qbad += int(q < half)
                depths.append(b)
                nb_live += 1
    nf = A.shape[0] * nch
    return dict(budget=budget, width=width, nb=nb, nf=nf, live=nb_live / nf,
                gamma=gamma / nf, gain=gain / nf, index=index / nf, mismatch=mismatch,
                qbad=qbad, kzero=kzero, depths=np.array(depths), field=field)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--bitrate", type=float, action="append", default=[])
    ap.add_argument("--budget", type=int, action="append", default=[])
    ap.add_argument("--frames", type=int, default=4000)
    args = ap.parse_args()

    x, sr = enc.read_wav(args.input)
    nfr = min(st.frame_count(x.shape[0], enc.N2), args.frames)
    frate = sr / (enc.N2 // 2)
    print(f"{args.input}  {sr} Hz  {x.shape[1]}ch  {nfr} frames")
    jobs = [(f"{r:g} kbit/s", r * 1000.0 / frate, None) for r in args.bitrate]
    jobs += [(f"budget {b} b/f", float(b), b) for b in args.budget]
    for label, bpf, budget in jobs:
        g = run(x, sr, nfr, bpf, budget)
        tot = g["gamma"] + g["gain"] + g["index"]
        dep = g["depths"]
        print(f"\n  {label}: budget {g['budget']} b/f, {g['width']}-bin bands, "
              f"{g['nb']} bands, {g['nf']} channel-frames")
        print(f"    live bands/frame {g['live']:.2f}   depth p50/p90/max "
              f"{np.percentile(dep, 50):.0f}/{np.percentile(dep, 90):.0f}/{dep.max():.0f}")
        print(f"    gamma {g['gamma']:7.2f} b/f   gain {g['gain']:7.2f} b/f   "
              f"index {g['index']:8.2f} b/f   total {tot:8.2f} b/f")
        print(f"    gamma+gain is {(g['gamma'] + g['gain']) / tot * 100:.1f}% of the pyramid "
              f"field, {g['gamma'] + g['gain']:.1f} b/f")
        print(f"    placer stopped early (k != K(b)): {g['mismatch']} of {int(g['live'] * g['nf'])}"
              f"   empty bands {g['kzero']}   gain under its top bit {g['qbad']}")
        f = g["field"]
        print(f"    measured frame_costs: scale {f[0] / g['nf']:.1f}  bits {f[1] / g['nf']:.1f}  "
              f"mant {f[2] / g['nf']:.1f}  fill {f[3] / g['nf']:.1f}  "
              f"shape {f[4] / g['nf']:.1f}  pvq {f[5] / g['nf']:.1f} b/f")


if __name__ == "__main__":
    main()
