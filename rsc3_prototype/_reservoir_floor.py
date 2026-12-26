"""Does the reservoir buy quality, or does it buy an ES number by muting frames?

The spread arms in `_reservoir_real.py` silence frames: on `_soup15` at 12 kbit/s, 121 of 353 frames
decode to nothing where the flat file put a couple of planes in every one. Global ES calls that a
win, because a quiet frame contributes little power, and the mean of a ratio is not a listening
test. This scores the frames instead of the file.

Arms, same bytes:

  flat      the uniform plane count. What ships.
  spread    the file-wide price floor, no insurance.
  F<k>      the price floor with each frame guaranteed at least k planes.

`bits_from_prices` takes a per-frame plane count, so the floor is a `maximum` between the price
rule's rank and k - the same auction, one rank per row, not a fourth allocator. k is a dial because
how much insurance is worth paying is precisely the unknown here.

What gets reported is the frame score, not the file score. A muted attack inside a quiet stretch
costs a listener more than the mean says, and an allocation that hides its price there will look
free in every number except the one that matters.

Run:  python _reservoir_floor.py
Env:  FIX="_soup15.wav"  BR="12"  DUR=15  FLOOR="1,2,4"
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
MAXB = r3.MAX_BITS_PER_COEF


def prices(A_db, thr):
    """The file's own price table, one row per frame, computed the way `allocate` computes it."""
    edges = enc.EDGES if enc.EDGES is not None else r3.band_edges(A_db.shape[1])
    bl = np.maximum(r3._band_level_db(A_db, edges), thr)
    share = r3.price_ref_db(bl)
    b = np.arange(1, MAXB + 1, dtype=np.float64)
    rows = []
    for s in range(0, A_db.shape[0], r3.CHUNK):
        e = min(s + r3.CHUNK, A_db.shape[0])
        part = None if share is None else share[s:e]
        rows.append(r3._price_chunk(A_db[s:e], thr[s:e], bl[s:e], b, 6.02, part))
    return np.concatenate(rows)


def ranks(flat, nfr, tau=None, floor_planes=None, planes=None):
    """Plane counts per frame.

    `planes` is the flat arm: one rank for the file. `tau` is the spread: buy every price that
    clears it. Both together with `floor_planes` is the insurance policy, because guaranteeing k
    planes to a frame is the same thing as taking that frame's rank up if the price rule left it
    below k.
    """
    if planes is not None:
        j = np.full(nfr, int(planes), np.int64)
    else:
        # Sum over coefficients *and* bit-planes: a rank is one number per frame, which is what
        # bits_from_prices asks a row for. Leaving the coefficient axis in is what makes a
        # "per-frame budget" look like a per-frame budget and then fail inside numpy.
        j = (flat > tau).reshape(nfr, -1, MAXB).sum(axis=(1, 2))
    if floor_planes is not None:
        j = np.maximum(j, int(floor_planes))
    return np.clip(j, 0, flat.shape[1]).astype(np.int64)


def frame_es(y, x, nfr):
    """ES frame by frame, so a quiet frame that went silent is visible."""
    out = np.full(nfr, np.nan)
    for f in range(nfr):
        a, b = f * HOP, min((f + 1) * HOP, x.size)
        if b <= a:
            continue
        s = slice(a, b)
        p = float(np.mean(x[s] ** 2))
        if p <= 1e-24:
            continue
        out[f] = 10.0 * math.log10(p / max(float(np.mean((y[s] - x[s]) ** 2)), 1e-300))
    return out


def frame_level(x, nfr):
    """How loud each frame is, in dBFS. A degradation in a frame nobody hears is not a cost."""
    out = np.full(nfr, -99.0)
    for f in range(nfr):
        a, b = f * HOP, min((f + 1) * HOP, x.size)
        if b > a:
            out[f] = 10.0 * math.log10(max(float(np.mean(x[a:b] ** 2)), 1e-12))
    return out


def main():
    dur = float(os.environ.get("DUR", "15"))
    rates = [float(v) for v in os.environ.get("BR", "12,24").split(",")]
    floors = [int(v) for v in os.environ.get("FLOOR", "1,2,4").split(",")]
    for clip in os.environ.get("FIX", "_soup15.wav,_cat15.wav").split(","):
        p = clip if os.path.isabs(clip) else os.path.join(HERE, clip)
        if not os.path.exists(p):
            print(f"SKIP {clip}", flush=True)
            continue
        for kbps in rates:
            x, sr = librosa.load(p, sr=48000, mono=True, duration=dur)
            x = np.ascontiguousarray(x, np.float64)
            secs = x.size / sr
            target = kbps * 1000.0 / (sr / HOP)
            enc.WIDTH = enc.auto_width(target)
            r3.BAND_WIDTH = enc.WIDTH
            enc.geometry(N2, sr, enc.WIDTH, erb=False)
            A = r3.amplitude(r3.analyse(x, N2)[0], N2)
            nfr, nc = A.shape
            A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
            thr = r3.threshold_dbfs(A_db, sr, nc, psycho=True)
            cap = int(nc * st.MAX_BITS)
            flat = prices(A_db, thr)

            def cost(j):
                return enc._price_bpf(A, A_db, thr, sr, j, True, True, "safe") * nfr

            lo, hi = 1, cap
            pu = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if cost(ranks(flat, nfr, planes=mid)) <= target * nfr:
                    pu = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            tgt = cost(ranks(flat, nfr, planes=pu))

            lo2, hi2 = -280.0, 130.0
            for _ in range(50):
                mid = 0.5 * (lo2 + hi2)
                if cost(ranks(flat, nfr, tau=mid)) > tgt:
                    lo2 = mid
                else:
                    hi2 = mid
            tau = hi2
            arms = [("flat", ranks(flat, nfr, planes=pu)), ("spread", ranks(flat, nfr, tau=tau))]
            for k in floors:
                lo3, hi3 = -280.0, 130.0
                for _ in range(50):
                    mid = 0.5 * (lo3 + hi3)
                    if cost(ranks(flat, nfr, tau=mid, floor_planes=k)) > tgt:
                        lo3 = mid
                    else:
                        hi3 = mid
                arms.append((f"F{k}", ranks(flat, nfr, tau=hi3, floor_planes=k)))

            print(f"\n== {os.path.basename(clip)}  {nfr} frames  {kbps:4.0f} kbit/s  "
                  f"flat budget {pu} planes  target {tgt / 8:,.0f} B", flush=True)
            lvl = frame_level(x, nfr)
            audible = lvl > -45.0
            fe0 = None
            es0 = None
            for label, j in arms:
                payload, recon = enc.encode_channel(A, sr, j, psycho=True, fill=True, mode="safe",
                                                    shape=True, build_recon=True, A_db=A_db,
                                                    thr=thr, fold=True)
                y = r3.synthesise(np.asarray(recon, np.float64) * (N2 / 4.0), N2, x.size)
                lo_i = 3 * N2
                err = float(np.mean((y[lo_i:-N2] - x[lo_i:-N2]) ** 2))
                es = 10.0 * math.log10(float(np.mean(x[lo_i:-N2] ** 2)) / max(err, 1e-300))
                fe = frame_es(y, x, nfr)
                ok = ~np.isnan(fe)
                if fe0 is None:
                    fe0, es0 = fe, es
                    delta = "  +0.00"
                    bad = "      "
                    hits = "  (base)"
                else:
                    d = np.where(ok, fe - fe0, np.nan)
                    delta = f"{es - es0:+6.2f}"
                    aud = np.where(audible & ok, d, np.nan)
                    hits = f"{int(np.sum(aud < -3.0)):3d} audible frames"
                    bad = f"{np.nanmin(aud):+6.2f}"
                print(f"   {label:7s} {len(payload) / 1e3:8.1f} kB  "
                      f"{8 * len(payload) / secs / 1e3:6.2f} kbit/s  "
                      f"planes {j.mean():7.1f} ({j.min():3d}..{j.max():4d})  "
                      f"zero-plane {int((j == 0).sum()):3d}/{nfr}  "
                      f"file ES {es:6.2f} ({delta})  frame ES p1/p50/p99 "
                      f"{np.nanpercentile(fe, [1, 50, 99]).round(1)}  "
                      f"worst audible frame {bad} dB   {hits}",
                      flush=True)


if __name__ == "__main__":
    main()
