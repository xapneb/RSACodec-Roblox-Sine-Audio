"""Would a per-band PRICE REFERENCE move bits into the starved region, and is it worth a bitstream?

`_hf_floor.py` showed the HF deficit is not the floor's fault. `legal = (thr < level) & (A > thr)`
means a threshold of -120 dBFS makes a quiet high band MORE sellable, not less, so nothing there is
being closed; the census says those bands are for sale and lose, by a median of 28 to 34 dB.

Why they lose is one line in `_price_chunk`: the rank is `band_level - 6.02*(b-1)`, with nothing
subtracted unless a caller passes `share_db`. And only the ear path ever does (`rsc3_encode.py`
line 375); `allocate` calls `waterfill_select` without it, so `share_db` is None and every band is
priced in absolute dBFS. A frame's auction is then a level race that natural spectra lose by rolling
off. That is a missing reference and not a wrong decision, which is why retuning the threshold was
never going to reach it.

The cheapest reference is the band's own long-term level: price by `level - reference`, so a band
buys bits for being loud *for its frequency* instead of loud in the file. But a decoder cannot derive
it without being told, and the bits that buy it are not written to any file here. So every number
this prints is an upper bound, and what it can honestly answer is the size of the movement and which
way it goes:

  --screen (default)  how many coefficients change bit count, and which groups the bits land in.
                      No file, no score, no claim beyond arithmetic.
  --score             additionally reconstructs under both allocations and prints the error. That
                      decoder does not exist yet, so this line is only allowed to say whether the
                      movement is worth encoding, never what a file would sound like.

Usage:  python _hf_ref.py [SRC ...] [--ladder 128,512] [--score] [--ref mean|median]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import librosa

import rsc3_codec as r3

GROUPS = (("low", 0.0, 0.5e3), ("0.5-2k", 0.5e3, 2e3), ("2-5k", 2e3, 5e3),
          ("5-10k", 5e3, 10e3), ("10-14k", 10e3, 14e3), ("14-18k", 14e3, 18e3),
          ("high", 18e3, 24e3))
WIDTHS = np.array([0.5e3, 1.5e3, 3e3, 5e3, 4e3, 4e3, 6e3], np.float64)


def frame_state(x, sr, n2):
    """Everything the allocator reads, plus the band geometry it prices on."""
    X, _ = r3.analyse(np.ascontiguousarray(x, np.float64), n2)
    A = r3.amplitude(X, n2)
    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    thr = np.asarray(r3.threshold_dbfs(A_db, sr, A.shape[1], psycho=True), np.float64)
    edges = r3.band_edges(A.shape[1])
    bl = np.maximum(r3._band_level_db(A_db, edges), thr)
    return A, A_db, thr, bl


def reference(bl, how):
    """The price reference, one value per bin.

    `mean` and `median` are the band's level over the whole file, which is what a transmitted
    long-term table would carry. They are the honest shape of the idea: a decoder given nothing
    cannot know them, so they are what the bitstream would have to pay for.
    """
    if how == "median":
        return np.median(bl, axis=0, keepdims=True)
    return np.mean(bl, axis=0, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav"])
    ap.add_argument("--ladder", default="128,512")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--n2", type=int, default=4096)
    ap.add_argument("--ref", choices=("mean", "median"), default="mean")
    ap.add_argument("--share", type=float, default=1.0,
                    help="how much of the long-term tilt is taken off the price, 1.0 = all of it")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()

    for path in args.src:
        x = librosa.load(path, sr=args.sr, mono=True)[0]
        A, A_db, thr, bl = frame_state(x, args.sr, args.n2)
        # A dial that silently does nothing is the failure mode this repo keeps naming, so the line
        # that would be a lie if `share` were never applied is printed with the number in it.
        ref = np.broadcast_to(args.share * reference(bl, args.ref), bl.shape)
        freqs = np.arange(A.shape[1]) * args.sr / args.n2
        print(f"\n== {os.path.basename(path)}  {len(x)/args.sr:.1f} s   grid {args.n2}   "
              f"reference = {args.share:.2f} x long-term {args.ref} of band level   "
              f"one channel, no fill, no ms")
        for budget in [int(v) for v in args.ladder.split(",")]:
            off = r3.waterfill_select(A_db, thr, bl, budget)
            on = r3.waterfill_select(A_db, thr, bl, budget, share_db=ref)
            # The off arm has to be the allocator the encoder runs, or this is comparing against a
            # model of the codec. Same inputs, so equality is the claim and the line says so.
            same = int((off != r3.allocate(A, args.sr, budget, psycho=True,
                                           A_db=A_db, thr=thr)).sum())
            print(f"   budget {budget:5d} b/f   "
                  f"{float((on != off).mean()) * 100:5.2f}% of coefficients change bits   "
                  f"(off arm is allocate() to {0 if same == 0 else same} coefficient differences)")
            print(f"      {'group':>8} {'bits % off':>11} {'bits % on':>10} {'shift':>7} "
                  f"{'bits/kHz off':>13} {'bits/kHz on':>12}")
            nb = off.shape[0]
            tot = float(off.sum())
            for (g, lo, hi), w in zip(GROUPS, WIDTHS):
                cols = (freqs >= lo) & (freqs < hi)
                b0 = float(off[:, cols].sum())
                b1 = float(on[:, cols].sum())
                print(f"      {g:>8} {100.0*b0/tot:10.1f} {100.0*b1/tot:10.1f} "
                      f"{100.0*(b1-b0)/tot:+6.1f}pp {b0/(w/1e3)/max(nb,1):12.2f} "
                      f"{b1/(w/1e3)/max(nb,1):12.2f}")
            if args.score:
                print(f"      {'arm':>17} {'plain ES':>10} {'gain-fit ES':>12} {'audible':>9}"
                      f"   {'audible, 10k up':>16}")
                for tag, bits in (("no reference", off), ("with reference", on)):
                    y = r3.synthesise(r3.quantise(A, bits) * (args.n2 / 4.0), args.n2, len(x))
                    es, esf, aud, aud_hi = ruler(x, A_db, thr, y, args.sr, args.n2, freqs)
                    print(f"      {tag:>17} {es:9.2f} dB {esf:10.2f} dB {aud:8.2f} dB"
                          f"   {aud_hi:14.2f} dB")


def ruler(x, A_db, thr, y, sr, n2, freqs):
    """The house rulers, on a reconstruction, with the threshold pinned to the off arm.

    The same slice and the same definitions as `_mask_shape.arm`, so a number here means the same
    thing as one printed there: signal-referenced error, the same error after a gain fit, and the
    error that sits above the mask, the last one split to say how much of it is in the region this
    whole question is about. `thr` is the off arm's, deliberately: an arm that graded itself with
    its own change is what `psy_audit.py` was written to stop.
    """
    sl = slice(3, A_db.shape[0] - 1)
    sig = float((10.0 ** (0.1 * A_db[sl])).sum())
    tp = 10.0 ** (0.1 * thr[sl])
    d = y - x
    E = r3.amplitude(r3.analyse(np.ascontiguousarray(d, np.float64), n2)[0], n2) ** 2
    lo, n = 3 * n2, max(len(x) - 4 * n2, 1)
    a, rec = x[lo:lo + n], y[lo:lo + n]
    g = float(np.dot(a, rec)) / max(float(np.dot(rec, rec)), 1e-300)
    spow = float(np.mean(a * a))
    es = 10.0 * np.log10(max(spow, 1e-300)) - 10.0 * np.log10(max(float(np.mean((a - rec) ** 2)),
                                                                 1e-300))
    esf = 10.0 * np.log10(max(spow, 1e-300)) - 10.0 * np.log10(
        max(float(np.mean((a - g * rec) ** 2)), 1e-300))
    aud = -10.0 * np.log10(max(float(np.maximum(0.0, E[sl] - tp).sum()) / max(sig, 1e-300), 1e-300))
    hi = freqs >= 10e3
    aud_hi = -10.0 * np.log10(max(float(np.maximum(
        0.0, E[sl][:, hi] - tp[:, hi]).sum()) / max(sig * hi.mean(), 1e-300), 1e-300))
    return es, esf, aud, aud_hi


if __name__ == "__main__":
    main()
