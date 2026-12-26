"""Would letting the bit budget move from frame to frame buy anything?

The rate control solves one budget for the file and spends it identically on every frame, so quality
tracks a frame's difficulty only by accident: a hard frame gets the same depth as an easy one, and a
frame the mask has mostly closed gets the same as one that is audible everywhere. A bit reservoir is
the fix everyone reaches for, but the design question comes first and the price model answers it
cheaply: `allocate` prices every bit, and the auction it prices is the auction that runs.

Two arms spend the same total:

  uniform     one budget for the file, per frame (what ships)
  per-frame   a budget per frame, chosen by marginal utility at the same total

Both arms go through the codec's own arithmetic rather than an approximation of it:

  depth    the auction's bit-plane selection at that budget, then band_padded_max, because a band
           cannot be coded at two depths and `band_bits` pays that bill
  bits     `frame_costs`' mantissa law per band, 1 + min(cb + n*(gb+1+b), W*(1+b)), with the writer's
           rule that a band at depth zero costs nothing, so opening a band costs its whole width
           whether or not it is loud
  error    the quantiser's own law: an open bin at step s errs by s^2/12 once the signal is above
           that floor, a bin under the step errs by its own energy because it quantises to zero, and
           a closed band errs by its full signal energy, which is how ES charges it

The per-frame arm is solved as a knapsack, not with a multiplier. A multiplier is the wrong tool on
this curve: the points are quantised, so every frame jumps from "spend everything" to "spend
nothing" within one value of lam and the target is never landed. The honest optimum is the convex
hull of each frame's (bits, error) points, spent in order of marginal utility per bit - the same
waterfill the codec runs on coefficients, one level up.

Rate is mantissa only, so the operating point is not the shipping rate: scale, bit and fill fields
add a per-frame constant that is close to the same in both arms. And no side of this can see the
fill, the shape field or the fold. This sizes the prize; it does not claim a dB for a file.

Run:  python _reservoir_model.py          FIX="a.wav,b.wav" BR="24,64" DUR=15 GRID=41
"""
from __future__ import annotations
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import librosa

import rsc3_codec as r3
import rsc3_encode as enc
import rsc3_stream as st

N2 = 4096
CHUNK = 24


def run(path, dur, kbps, erb=False, quiet=False, grid=41, floor=0.0):
    """Price one budget for the file against a budget per frame.

    `floor` is the part of this that a builder would actually have to defend: the fraction of the
    mean frame's bits that every frame is guaranteed. A perfect reservoir gives silent frames zero
    planes, and on a sparse clip most of the prize can be that and nothing else.
    """
    t0 = time.time()
    x, sr = librosa.load(path, sr=48000, mono=True, duration=dur)
    x = np.ascontiguousarray(x, np.float64)
    nfr = st.frame_count(len(x), N2)
    target = kbps * 1000.0 / (sr / (N2 // 2))
    if erb:
        raise NotImplementedError(
            "this model is flat-grid only. Bands here are a rectangle - `A.reshape(nfr, nb, W)` and "
            "`band_padded_max` across `W` - and the ERB grid is ragged, so nothing about that "
            "reshape means anything. `geometry` would happily publish edges this function then "
            "ignores, and a probe that prices one grid while describing another is how a claim "
            "becomes unfalsifiable.")
    # The width is the encoder's own rule for this rate, not the module default: `geometry` publishes
    # WIDTH_PAD, and the `global WIDTH` line lives in main(). Read it the way _dead_signal does. A
    # reservoir's whole prize is how much band granularity the waterfill is allowed to move, so
    # pricing 16-wide bands for a codec that writes 32 does not just shift the rate, it changes the
    # answer: narrower bands flatten band_padded_max and make a dead band cost half as much to open.
    enc.WIDTH = enc.auto_width(target)
    r3.BAND_WIDTH = enc.WIDTH
    enc.geometry(N2, sr, enc.WIDTH, erb=False)
    W = enc.WIDTH
    A = r3.amplitude(r3.analyse(x, N2)[0], N2)
    nc = A.shape[1]
    nb = nc // W
    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    thr = r3.threshold_dbfs(A_db, sr, nc, psycho=True)
    blevel = r3._band_level_db(A_db, enc.EDGES if enc.EDGES is not None
                               else r3.band_edges(nc))
    bl = np.maximum(blevel, thr)
    MB = r3.MAX_BITS_PER_COEF
    n = nc * MB
    ladder = np.arange(1, MB + 1, dtype=np.float64)

    flat, srt = [], []
    for s in range(0, nfr, r3.CHUNK):
        e = min(s + r3.CHUNK, nfr)
        f = r3._price_chunk(A_db[s:e], thr[s:e], bl[s:e], ladder, 6.02)
        flat.append(f)
        srt.append(np.sort(f, axis=1))
    flat = np.concatenate(flat, axis=0)
    srt = np.concatenate(srt, axis=0)
    rows = np.arange(nfr)

    band_lvl = np.maximum(10.0 ** (blevel / 20.0), 1e-30).reshape(nfr, nb, W)[:, :, 0]
    A3 = A.reshape(nfr, nb, W)
    sig_fr = (A3 * A3).reshape(nfr, -1).sum(axis=1)
    gb = int(st.gap_bits_w(W))
    cb = int(st.count_bits_w(W))

    def curve(B):
        """Error and mantissa bits of every frame at the per-frame budget B.

        The floor is the B-th largest price, so at most B bit-planes clear it and ties go unbought,
        exactly as `bits_from_prices`.
        """
        if int(B) <= 0:
            return sig_fr.copy(), np.zeros(nfr)
        j = min(int(B), n - 1)
        floor = srt[:, n - 1 - j]
        err = np.empty(nfr)
        bits = np.empty(nfr)
        for s in range(0, nfr, CHUNK):
            e = min(s + CHUNK, nfr)
            d3 = (flat[s:e] > floor[s:e, None]).reshape(e - s, nc, MB).sum(axis=2)
            d3 = d3.reshape(e - s, nb, W).max(axis=2)                    # band_padded_max
            step = np.where(d3 > 0, band_lvl[s:e] * np.exp2(-d3.astype(np.float64)), 0.0)[..., None]
            live = d3[..., None] > 0
            ebin = np.where(live, np.minimum(step * step / 12.0, A3[s:e] * A3[s:e]),
                            A3[s:e] * A3[s:e])
            nz = np.where(d3 > 0, (np.abs(A3[s:e]) > step / 2.0).sum(axis=2), 0)
            b1 = np.maximum(d3, 1)
            # `if b[j] <= 0: continue` is the whole economics of this probe: a dead band is not
            # written at all, so a frame's floor is what its live bands cost, not a per-band tax.
            per = np.where(d3 > 0, 1.0 + np.minimum(cb + nz * (gb + 1 + b1), W * (1 + b1)), 0.0)
            err[s:e] = ebin.reshape(e - s, -1).sum(axis=1)
            bits[s:e] = per.sum(axis=1)
        return err, bits

    P = np.unique(np.round(np.geomspace(1, n, grid)).astype(np.int64))
    P = np.sort(np.concatenate([[0, 1], P]))
    Dc = np.empty((nfr, P.size))
    Bc = np.empty((nfr, P.size))
    for i, p in enumerate(P):
        Dc[:, i], Bc[:, i] = curve(p)

    # The uniform arm: the single budget the file would ship, landing just under the target.
    ok = Bc.sum(axis=0) <= target * nfr
    i_u = int(np.flatnonzero(ok)[-1]) if ok.any() else int(np.argmin(Bc.sum(axis=0)))
    uB, uD = Bc[:, i_u].sum(), Dc[:, i_u].sum()

    # Per-frame hulls. Drop any point that costs more and errs more; then the lower convex hull, so
    # the kinks that only come from a quantised grid are convexified and not counted as a win.
    hulls = []
    for f in range(nfr):
        pts = sorted(zip(Bc[f].tolist(), Dc[f].tolist()))
        keep, lo_d = [], np.inf
        for b, d in pts:                       # a bigger budget has to buy a smaller error
            if d < lo_d:
                keep.append((b, d))
                lo_d = d
        h = keep[:1]
        for p in keep[1:]:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0.0:
                h.pop()
            h.append(p)
        hulls.append(h)

    forced = np.zeros(nfr)
    if floor > 0.0:
        need = floor * uB / nfr
        for f in range(nfr):
            h = hulls[f]
            j = 0
            while j < len(h) - 1 and h[j][0] < need:
                j += 1
            forced[f] = h[j][0]
            hulls[f] = h[j:]                 # the frame may not be seen below this, so the hull starts here
        # A frame whose hull is one point buys nothing at any budget: the mask closed every band it
        # has, so there is no purchasable option to guarantee it and the floor passes straight over
        # it. That is the part of the guarantee a builder cannot make, and it is worth counting.
        no_floor = int((forced == 0.0).sum())

    seg = []
    for f, h in enumerate(hulls):
        for i in range(1, len(h)):
            b = h[i][0] - h[i - 1][0]
            d = h[i - 1][1] - h[i][1]
            if b > 0 and d > 0:
                seg.append((d / b, f, i, b))
    seg.sort(key=lambda s: -s[0])
    prefix = np.zeros(nfr, np.int64)
    spent = forced.copy()
    left = float(uB) - float(forced.sum())
    for _u, f, i, b in seg:
        if i == prefix[f] + 1 and b <= left:      # a step needs the cheaper one, and the cash
            prefix[f] += 1
            spent[f] += b
            left -= b
    b_a = np.array([hulls[f][prefix[f]][0] for f in range(nfr)], np.float64)
    d_a = np.array([hulls[f][prefix[f]][1] for f in range(nfr)], np.float64)
    B_a, D_a = spent.sum(), d_a.sum()

    p_sig = float(sig_fr.sum())
    es_u = 10 * np.log10(p_sig / max(uD, 1e-300))
    es_a = 10 * np.log10(p_sig / max(D_a, 1e-300))
    if not quiet:
        print(f"== {os.path.basename(path)} {dur:g}s {nfr} frames {kbps} kbit/s "
              f"(target {target:.0f} b/f, width {W}, {nb} bands, {nc} bins)", flush=True)
        print(f"   uniform    B={P[i_u]:7d}    model ES {es_u:6.2f} dB  bits {uB:12.0f}"
              f"  {uB / nfr:7.1f} b/f", flush=True)
        print(f"   per-frame  {len(P)}-step hull{'' if floor == 0.0 else f' floor {floor:.2f}'}"
              f"   model ES {es_a:6.2f} dB  bits {B_a:12.0f}"
              f"  {B_a / nfr:7.1f} b/f   gain {es_a - es_u:+5.2f} dB", flush=True)
        print(f"   bits/frame   p5 {np.percentile(b_a, 5):8.1f} "
              f"p50 {np.percentile(b_a, 50):8.1f} p95 {np.percentile(b_a, 95):8.1f} "
              f"max {b_a.max():8.1f}  (uniform {uB / nfr:8.1f})", flush=True)
        if floor > 0.0:
            over = B_a - uB
            paid = (f"rate NOT matched, overspent {100 * over / uB:.1f}%" if over > 100.0
                    else f"{B_a / nfr:.1f} b/f, matched")
            print(f"   floor          {no_floor:3d} of {nfr} frames had no option to guarantee"
                  f"   {paid}", flush=True)
        print(f"   moved        {int((spent > 0).sum())}/{nfr} frames spent above the free point,"
              f" {int((b_a >= P[i_u]).sum())} above the uniform budget,"
              f" leftover {left:6.0f} b   {time.time() - t0:.0f}s", flush=True)
    return es_a - es_u


if __name__ == "__main__":
    HERE = os.path.dirname(os.path.abspath(__file__))
    for f in os.environ.get("FIX", "_cat15hf.wav,_soup15.wav,_cat15.wav").split(","):
        p = f if os.path.isabs(f) else os.path.join(HERE, f)
        if not os.path.exists(p):
            print(f"SKIP {f}", flush=True)
            continue
        for br in [int(v) for v in os.environ.get("BR", "24,64").split(",")]:
            run(p, float(os.environ.get("DUR", "15")), br,
                erb=os.environ.get("ERB", "0") == "1",
                grid=int(os.environ.get("GRID", "41")),
                floor=float(os.environ.get("FLOOR", "0")))
