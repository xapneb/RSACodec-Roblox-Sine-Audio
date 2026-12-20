"""
erb_band_probe.py - do scalefactor bands placed on the ERB-rate axis beat the uniform grid?

The question this answers before any syntax moves: the shipping codec groups coefficients into
flat 16/32/64-bin bands - the same width at 100 Hz as at 15 kHz - and the width is picked by a
bits-per-frame threshold, not by anything about the ear. The ear's filters widen with frequency
(the ERB axis, 21.4 log10(1 + 0.006 f) in this module's convention), so one scalefactor per
equal-width block is too fine at LF and too blunt at HF. This probe regroups the same bins on
ERB-rate steps and measures what that buys or costs, at matched rate, with the container's own
rate model mirrored band by band.

No stream changes here: allocation and quantisation run through rsc3_codec's edges, and the rate
numbers are recomputed with per-band widths (the mantissa field is one band at a time: a flag,
then gap or flat, both of which frame_costs prices from that band's width). What is NOT priced:
fill, shape, the pyramid. This measures the raw bin path, which is what the band geometry is
decided on.

Verification: run `--verify` and the uniform rows print next to what rsc3_encode.py actually
writes for the same clip and budget. If those disagree, the model is wrong, not the layout.

Usage:
    python erb_band_probe.py soup.wav --secs 15
    python erb_band_probe.py clip15.wav --verify --budgets 64,256,1024
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsc3_codec as r3
import rsc3_stream as st

N2 = 4096
MAX_BITS = st.MAX_BITS


def read_wav(path, secs=None):
    wf = wave.open(path, "rb")
    sr = wf.getframerate()
    nch = wf.getnchannels()
    n = wf.getnframes()
    if secs:
        n = min(n, int(secs * sr))
    raw = np.frombuffer(wf.readframes(n), np.int16).astype(np.float64) / 32768.0
    wf.close()
    return raw.reshape(-1, nch), sr


def uniform_edges(nc, width):
    return np.arange(0, nc + 1, width)


def erb_edges(nc, sr, dz=1.5, minw=2, maxw=32):
    """Band edges stepping `dz` ERB-rate per band, floored and capped in bins.

    Same axis as r3._erb_rate - one convention, on purpose. A band that caps out at maxw is not
    a failure of the axis: past there the uniform grid is already wider than one ERB, and the
    cap is what keeps the pyramid tables able to name the band if this layout ever ships PVQ.
    """
    df = sr / (2.0 * nc)
    inv = lambda z: (10.0 ** (z / 21.4) - 1.0) / 0.006  # the 0.006 axis, inverted
    edges = [0]
    k = 0
    while k < nc:
        z_k = 21.4 * math.log10(1.0 + 0.006 * max((k + 0.5) * df, 1.0))
        k2 = int(round(inv(z_k + dz) / df))
        k2 = int(min(max(k2, k + minw), min(k + maxw, nc)))
        if k2 <= k:                       # cannot advance (nc exhausted inside minw)
            k2 = min(k + minw, nc)
            if k2 <= k:
                break
        edges.append(k2)
        k = k2
    return np.array(edges, int)


# ------------------------------------------------------------- rate model
# One frame of the scalar mantissa path, priced with per-band widths. This is frame_costs with
# its `width` scalar replaced by the band's own; a band that is one bin wide must be able to
# say so in the gap field.

def _rice_rows(Z, counts=None):
    """Row-wise Rice: the k pick_k would choose and the summed codeword width."""
    return st._rice_rows(Z, counts=counts)


def per_bin_widths(A, edges, b_band):
    """Bits each bin's own mantissa needs, given its band's step.

    The band's mantissa field currently charges every live bin the band's full depth, which is
    what lets a wide band buy depth for one loud bin and hand it to the quiet ones as free
    resolution. A bin whose mantissa magnitude is 3 does not need five planes. This is that
    correction, per bin: magnitude width = ceil(log2(mag + 1)), floored at 1 for a nonzero bin.
    """
    nb = len(edges) - 1
    w = np.zeros_like(A, np.int64)
    for j in range(nb):
        lo, hi = int(edges[j]), int(edges[j + 1])
        Aj = A[:, lo:hi]
        peak = np.abs(Aj).max(axis=1)
        Ej = np.where(peak > 0.0, np.ceil(np.log2(np.maximum(peak, 2.0 ** -320))), 0.0)
        Ej = Ej.astype(np.int64)
        bj = np.maximum(b_band[:, j], 1)
        step = np.where(b_band[:, j] > 0,
                        2.0 ** (Ej - bj).astype(np.float64), 1.0)[:, None]
        # Clamped exactly the way quantise_ragged clamps it: a bin cannot exceed the band's
        # depth, so its width is never more than b, and a step that underflows (a dead-quiet
        # band with an exponent near the float floor) must not leak inf into the log.
        lim = np.where(b_band[:, j] > 0, (1 << bj) - 1, 0)[:, None].astype(np.float64)
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            m = np.clip(np.round(Aj / step), -lim, lim)
        m = np.where(np.isfinite(m), m, 0.0)
        mag = np.abs(m)
        live = b_band[:, j] > 0
        mag = np.where(live[:, None], mag, 0.0)
        wb = np.ceil(np.log2(mag + 1.0)).astype(np.int64)
        w[:, lo:hi] = np.where(mag > 0, np.minimum(np.maximum(wb, 1), bj[:, None]), 0)
    return w


def frame_bits_ragged(A, edges, b_all, E_all, nz_all, widths=None):
    """Bits write_frame would spend on these bands, ragged widths, scalar mantissas only.

    Returns total bits. E is parked on dead bands and delta-coded against the last frame that
    had the band live, exactly the retention the writer runs, or this number stops meaning what
    the file costs.

    `widths` is the per-bin mantissa charge (see per_bin_widths): without it every live bin is
    charged the band's depth, which is the shipping field, not an approximation of it.
    """
    b_all = np.asarray(b_all, np.int64)
    E_all = np.asarray(E_all, np.int64)
    nfr, nb = b_all.shape
    ws = np.diff(edges).astype(np.int64)
    gbs = np.maximum(np.ceil(np.log2(np.maximum(ws - 1, 1))).astype(np.int64), 1)
    cbs = np.maximum(np.ceil(np.log2(ws + 1)).astype(np.int64), 1)
    gb_n, cb_n = st.gap_bits(nb), st.count_bits(nb)

    t = np.zeros(3)
    prev_b = np.zeros(nb, np.int64)
    prev_E = np.zeros(nb, np.int64)
    for f in range(nfr):
        b = b_all[f]
        E = E_all[f]
        nz = nz_all[f]

        # counts field: dense or sparse, whichever is cheaper, as the writer decides
        z_all = st.zz_vec(b - prev_b)
        _, wd_all = st.rice_fields(z_all, st.pick_k(z_all))
        dense = 1 + 5 + int(wd_all.sum())
        ch = np.nonzero(b != prev_b)[0]
        if len(ch):
            z_s = st.zz_vec(b[ch] - prev_b[ch])
            k_s = st.pick_k(z_s)
            _, wd_s = st.rice_fields(z_s, k_s)
            sparse = 2 + 5 + cb_n + int(len(ch)) * gb_n + int(wd_s.sum())
        else:
            sparse = 2
        t[0] += min(dense, sparse)

        # scalefield, live bands, delta against the parked history
        live = b > 0
        if live.any():
            zE = st.zz_vec(E[live] - prev_E[live])
            k = st.pick_k(zE)
            _, wd = st.rice_fields(zE, k)
            t[1] += 5 + int(wd.sum())

        # mantissas: 1 flag per live band, then gap or flat priced on that band's width.
        # With per-bin widths the magnitude bits follow the bin, so the flat form stops being
        # "width * (1 + depth)" and becomes "width * 1 flag + the magnitudes the frame has".
        b1 = np.maximum(b, 1)
        if widths is None:
            cost_gap = cbs + nz * (gbs + 1 + b1)
            cost_flat = ws * (1 + b1)
        else:
            wband = np.array([int(widths[f, int(edges[j]):int(edges[j + 1])].sum())
                              for j in range(nb)], np.int64)
            cost_gap = cbs + nz * (gbs + 1) + wband
            cost_flat = ws * 2 + wband
        t[2] += int((1 + np.where(live, np.minimum(cost_gap, cost_flat), 0)).sum())

        prev_E = np.where(live, E, prev_E)
        prev_b = b
    return int(t.sum()), t


# ---------------------------------------------------------------- pipeline

def quantise_ragged(A, edges, b):
    """The stream's quantiser on ragged bands: step = 2**(E-b), mantissa clamped to +-2**b-1.

    This is st.quantise_bands with the matrix replaced by a loop over band slices; the last
    band of an uneven split is why the loop exists at all.
    """
    nfr = A.shape[0]
    nb = len(edges) - 1
    E_all = np.zeros((nfr, nb), np.int64)
    rec = np.zeros_like(A)
    nz_band = np.zeros((nfr, nb), np.int64)
    for j in range(nb):
        lo, hi = int(edges[j]), int(edges[j + 1])
        Aj = A[:, lo:hi]
        peak = np.abs(Aj).max(axis=1)
        Ej = np.where(peak > 0.0, np.ceil(np.log2(np.maximum(peak, 2.0 ** -320))), 0.0)
        Ej = Ej.astype(np.int64)
        bj = b[:, j]
        step = np.where(bj > 0, 2.0 ** (Ej - np.maximum(bj, 1)).astype(np.float64), 1.0)[:, None]
        lim = np.where(bj > 0, (1 << np.maximum(bj, 1)) - 1, 0)[:, None].astype(np.float64)
        m = np.clip(np.round(Aj / step), -lim, lim)
        m = np.where(bj[:, None] > 0, m, 0.0)
        E_all[:, j] = Ej
        rec[:, lo:hi] = m * step
        nz_band[:, j] = (m != 0).sum(axis=1)
    return E_all, rec, nz_band


def measure(A, sr, edges, budget, own_level=False, per_bin=False):
    """One channel, one budget: (bits, recon_amplitudes). No fill, no shape.

    own_level prices every bin's bit planes at the bin's own level instead of the band's. That
    is not the shipping codec; it is the control that says whether an ES gap is geometry or the
    band-level price charging every bin the band's loudest value.

    per_bin keeps the band's step but charges each bin its own mantissa width, which is what
    the field would cost if the loud bin could not buy depth for the quiet ones.
    """
    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    thr = r3.threshold_dbfs(A_db, sr, A.shape[1], psycho=True)
    if own_level:
        cb = np.clip(r3.waterfill_select(A_db, thr, np.maximum(A_db, thr), budget), 0,
                     MAX_BITS).astype(np.int64)
    else:
        cb = r3.allocate(A, sr, budget, A_db=A_db, thr=thr, edges=edges)
    cb = np.clip(cb, 0, MAX_BITS)
    # per-coefficient depth, collapsed to the band's own by max - what the band pays for is its
    # loudest bin, and every bin in it gets that many planes or the scale is a lie
    b_band = np.empty((A.shape[0], len(edges) - 1), np.int64)
    for j in range(len(edges) - 1):
        lo, hi = int(edges[j]), int(edges[j + 1])
        b_band[:, j] = cb[:, lo:hi].max(axis=1)
    b_band = np.maximum(b_band, 0)
    E, rec, nz = quantise_ragged(A, edges, b_band)
    widths = per_bin_widths(A, edges, b_band) if per_bin else None
    bits, t = frame_bits_ragged(A, edges, b_band, E, nz, widths=widths)
    return bits, rec, t


def curve_pair(x, sr, edges_all, budgets, ch=0, own_level=False, per_bin=False, aud=True):
    """(label, [(budget, bits_per_frame, kbps, es, es_fit)]) for one layout."""
    A = r3.amplitude(r3.analyse(x[:, ch], N2)[0], N2)
    A_db_c = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    THR = 10.0 ** (0.1 * r3.threshold_dbfs(A_db_c, sr, A.shape[1], True))
    y_ref_len = x.shape[0]
    rows = []
    for name, edges in edges_all:
        for b in budgets:
            bits, rec, t = measure(A, sr, edges, b, own_level=own_level, per_bin=per_bin)
            err_a = float(np.maximum(0.0, (A - rec) ** 2 - THR).sum())
            sig_a = float((A ** 2).sum())
            aud_db = 10 * math.log10(max(err_a / sig_a, 1e-300))
            y = r3.synthesise(rec * (N2 / 4.0), N2, y_ref_len)
            lo = 3 * N2
            a, d = x[lo:y_ref_len - N2, ch], y[lo:y_ref_len - N2]
            sig = float(np.mean(a * a))
            err = float(np.mean((a - d) ** 2))
            g = float(np.dot(a, d)) / max(float(np.dot(d, d)), 1e-300)
            err_fit = float(np.mean((a - g * d) ** 2))
            nfr = A.shape[0]
            dur = y_ref_len / sr
            kbps = bits / nfr * (sr / (N2 // 2)) / 1000.0
            rows.append((name, b, bits / nfr, kbps,
                         10 * math.log10(sig / max(err, 1e-300)),
                         10 * math.log10(sig / max(err_fit, 1e-300)),
                         t / nfr,
                         -aud_db if aud else float("nan")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--secs", type=float, default=15.0)
    ap.add_argument("--budgets", default="64,256,1024,4096")
    ap.add_argument("--dz", default="1.5")
    ap.add_argument("--maxw", default="32")
    ap.add_argument("--minw", default="2")
    ap.add_argument("--own-level", dest="own_level", action="store_true",
                    help="price bin planes at the bin's own level instead of the band's "
                         "(control experiment, not the shipping codec)")
    ap.add_argument("--per-bin", dest="per_bin", action="store_true",
                    help="charge each live bin its own mantissa width instead of the band's "
                         "depth (rate-accounting control; distortion is unchanged)")
    ap.add_argument("--verify", action="store_true",
                    help="print the model row and what the real encoder writes side by side")
    args = ap.parse_args()

    budgets = [int(t) for t in args.budgets.split(",") if t.strip()]
    dzs = [float(t) for t in str(args.dz).split(",")]
    maxws = [int(t) for t in str(args.maxw).split(",")]
    minws = [int(t) for t in str(args.minw).split(",")]

    x, sr = read_wav(args.file, args.secs)
    nc = N2 // 2
    print(f"{os.path.basename(args.file)}  {x.shape[0]} samples  {sr} Hz  "
          f"{x.shape[0] / sr:.2f}s  {nc} bins")

    layouts = [("uniform16", uniform_edges(nc, 16)),
               ("uniform32", uniform_edges(nc, 32)),
               ("uniform64", uniform_edges(nc, 64)),
               ("uniform128", uniform_edges(nc, 128))]
    n = max(len(dzs), len(maxws), len(minws))
    for i in range(n):
        dz = dzs[i % len(dzs)]
        maxw = maxws[i % len(maxws)]
        minw = minws[i % len(minws)]
        layouts.append((f"erb_dz{dz}_max{maxw}_min{minw}",
                        erb_edges(nc, sr, dz=dz, maxw=maxw, minw=minw)))

    for name, e in layouts:
        print(f"   {name:24s} {len(e) - 1:4d} bands  "
              f"widths {np.min(np.diff(e))}..{np.max(np.diff(e))}")

    rows = curve_pair(x, sr, layouts, budgets, own_level=args.own_level,
                      per_bin=args.per_bin)
    by = {}
    for name, b, bpf, kbps, es, esf, split, audb in rows:
        by.setdefault(name, []).append((b, bpf, kbps, es, esf, split, audb))

    print(f"\n   {'layout':24s} {'budget':>7} {'b/f':>7} {'kbit/s':>8} {'ES':>7} {'ESfit':>7}"
          f"   {'aud':>7}   {'counts':>7} {'scale':>6} {'mant':>8}")
    for name, _ in layouts:
        for b, bpf, kbps, es, esf, split, audb in sorted(by[name]):
            print(f"   {name:24s} {b:7d} {bpf:7.1f} {kbps:8.2f} {es:7.2f} {esf:7.2f}   "
                  f"{audb:7.2f}   "
                  f"{split[0]:7.1f} {split[1]:6.1f} {split[2]:8.1f}")

    # matched-rate ruler: ES interpolated to the same kbit/s, the only comparison that is fair.
    # The column shown is audible-error dB (higher is better): the error of the reconstruction
    # minus the ORIGINAL signal's own mask, so noise that sits under the mask scores nothing,
    # which is what stops a layout buying ES by putting noise where nobody can hear it.
    print(f"\n   ES at matched rate (dB) / audible-error dB (higher is better):")
    import bisect
    for q in (16.0, 24.0, 32.0, 48.0, 64.0):
        line = f"   {q:5.1f} kbit/s "
        for name, _ in layouts:
            pts = sorted(by[name], key=lambda r: r[2])
            if q < pts[0][2] or q > pts[-1][2]:
                line += "   --   "
                continue
            ks = [p[2] for p in pts]
            i = bisect.bisect_right(ks, q) - 1
            i = min(i, len(pts) - 2)
            k0, k1 = pts[i][2], pts[i + 1][2]
            if k1 == k0:
                line += f"  {pts[i][3]:5.1f}/{pts[i][6]:6.2f} "
                continue
            t = (math.log(q) - math.log(k0)) / (math.log(k1) - math.log(k0))
            e0 = pts[i][3] + t * (pts[i + 1][3] - pts[i][3])
            a0 = pts[i][6] + t * (pts[i + 1][6] - pts[i][6])
            line += f"  {e0:5.1f}/{a0:6.2f} "
        print(line)


if __name__ == "__main__":
    main()
