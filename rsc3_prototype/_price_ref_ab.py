"""Does the price reference pay through the container, at a rate both arms can write?

`_hf_ref.py` said a third of the long-term band tilt comes off the rank and the arm is worth an
encode. That was arithmetic on the allocation: no fill, no shape, no side info, no header, and a
budget the mantissa spent exactly. None of that survives contact with the encoder. Bits that move
into a band change what the fill field has to say about it, and the shape field prices dead bands
separately, so the file the two arms write is not the same length. Which is the only thing worth
finding out.

So: both arms go through `encode_channel` on the same budget ladder, and the comparison is read at
matched kbit/s and not at matched budget. Equal budget is not equal rate here, and an arm that reads
better while writing a bigger file has told you nothing.

Two things this cannot do and says so before it runs:

  - The reference is computed inside `allocate`, from the channel it is given, so it costs nothing and
    the decoder never sees it. That is not an advantage to claim, it is a fact about where the
    allocation lives, and it means the only cost this arm pays is the bits it spends differently.
  - It reaches the scalar rank only. `--pvq` prices bands through the auditory filter, so a run with
    that flag on is measuring a different price model and would report a reference that did nothing.

The ruler is pinned to the off arm. The mask is not what this dial moves, so the pinned threshold is
the ordinary one - but it is taken once and reused, because an arm that scores itself against the
consequences of its own change is not measured, it is negotiated.

Usage:  python _price_ref_ab.py [SRC ...] [--ladder 16,64,256,1024] [--at 24] [--shares 0.15,0.30]
"""
import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import librosa

import rsc3_codec as r3
import rsc3_encode as enc

N2 = 4096


def arm(x, sr, budgets, share, score_mask, n2=N2):
    """One arm's rate/quality curve through the container, with the dial set only while it encodes.

    Rows are `(budget, bits per frame, kbit/s per channel, plain ES, gain-fitted ES, audible)`, the
    same layout `rate_curve.curve` writes, so a number from here is comparable to one from there.
    """
    r3.PRICE_REF_SHARE = float(share)
    try:
        dur = x.shape[0] / sr
        nfr = r3.amplitude(r3.analyse(x[:, 0], n2)[0], n2).shape[0]
        A = r3.amplitude(r3.analyse(np.ascontiguousarray(x[:, 0], np.float64), n2)[0], n2)
        A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
        rows = []
        for b in budgets:
            p, rec = enc.encode_channel(A, sr, b, psycho=True, fill=True, mode="safe")
            y = r3.synthesise(rec * (n2 / 4.0), n2, x.shape[0])
            E = r3.amplitude(r3.analyse(y - x[:, 0], n2)[0], n2) ** 2
            sl = slice(3, min(E.shape[0], A_db.shape[0], nfr) - 1)
            aud_e = float(np.maximum(0.0, E[sl] - 10.0 ** (0.1 * score_mask[sl])).sum())
            aud_s = float((10.0 ** (0.1 * A_db[sl])).sum())
            lo, n = 3 * n2, max(x.shape[0] - 4 * n2, 1)
            a, d = x[lo:lo + n, 0], y[lo:lo + n]
            g = float(np.dot(a, d)) / max(float(np.dot(d, d)), 1e-300)
            sig = float(np.mean(a * a))
            err = float(np.mean((a - d) ** 2))
            errf = float(np.mean((a - g * d) ** 2))
            bits = len(p) * 8
            rows.append((b, bits / nfr, bits / dur / 1000.0,
                         10.0 * math.log10(sig / max(err, 1e-300)),
                         10.0 * math.log10(sig / max(errf, 1e-300)),
                         -10.0 * math.log10(max(aud_e, 1e-300) / max(aud_s, 1e-300))))
        return rows
    finally:
        r3.PRICE_REF_SHARE = 0.0


def read_at(rows, kbit):
    """The arm's two quality rulers at a pinned rate, off its own curve."""
    x = np.log10(np.array([r[2] for r in rows]))
    if not (x.min() <= math.log10(kbit) <= x.max()):
        return None
    j = min(max(int(np.searchsorted(x, math.log10(kbit))), 1), len(x) - 1)
    w = (math.log10(kbit) - x[j - 1]) / max(x[j] - x[j - 1], 1e-12)
    return (float(rows[j - 1][4] * (1.0 - w) + rows[j][4] * w),
            float(rows[j - 1][5] * (1.0 - w) + rows[j][5] * w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav", "_soup15.wav"])
    ap.add_argument("--ladder", default="16,64,256,1024")
    ap.add_argument("--at", type=float, default=24.0, help="kbit/s the comparison is read at")
    ap.add_argument("--shares", default="0.15,0.30,0.45")
    args = ap.parse_args()

    budgets = [int(v) for v in args.ladder.split(",")]
    for path in args.src:
        x, _ = librosa.load(path, sr=48000, mono=True)
        x = np.asarray(x, np.float64).reshape(-1, 1)
        A_db = 20.0 * np.log10(np.maximum(np.abs(r3.amplitude(
            r3.analyse(np.ascontiguousarray(x[:, 0], np.float64), N2)[0], N2)), 1e-30))
        # The ruler is the off arm's mask, taken once. This dial does not touch the mask, but a
        # threshold read back after an encode would be a different quantity and a silent one.
        r3.PRICE_REF_SHARE = 0.0
        score_mask = np.atleast_2d(r3.threshold_dbfs(A_db, 48000, A_db.shape[1], psycho=True))

        off = arm(x, 48000, budgets, 0.0, score_mask)
        print(f"\n== {os.path.basename(path)}   ladder {args.ladder}   read at "
              f"{args.at:.0f} kbit/s/ch   --no-ms, one channel, fill on, shape off")
        print("   budget ladder, one row per arm:")
        for r in off:
            print(f"      off   b{r[0]:5d}  {r[2]:6.2f} kbit/s   ES {r[3]:6.2f}   "
                  f"fit {r[4]:6.2f}   audible {r[5]:6.2f}")
        ref = read_at(off, args.at)
        if ref is None:
            print(f"   the off arm never reaches {args.at:.0f} kbit/s, so there is nothing to read")
            continue
        for share in [float(v) for v in args.shares.split(",")]:
            got = read_at(arm(x, 48000, budgets, share, score_mask), args.at)
            if got is None:
                print(f"      share {share:.2f}   never reaches {args.at:.0f} kbit/s")
                continue
            print(f"      share {share:.2f}   gain-fitted ES {ref[0]:6.2f} -> {got[0]:6.2f} "
                  f"({got[0] - ref[0]:+.2f})   audible {ref[1]:6.2f} -> {got[1]:6.2f} "
                  f"({got[1] - ref[1]:+.2f})  dB, both rulers at the same rate", flush=True)


if __name__ == "__main__":
    main()
