"""What raising a masking threshold costs, before spending a single encode on finding out.

The encoder decides in two steps that do different jobs. `_price_chunk` gates what may be bought,
as `legal = (thr < level) & (A > thr)`; `bits_from_prices` takes the frame's `budget` highest
prices and buys those. So a threshold does not open or close bands at its own rate - it moves
which prices exist, and the rank cut decides whether that is worth anything. This is the number you
want before running an arm: at a given planes-per-frame, how many bought prices a threshold change
actually costs.

Arms are a uniform shift, because that is the shape of every mask dial this codec has - strength,
openness, a floor - and none of them is a curve worth reconstructing to ask the question. The
threshold comes from the real model, `threshold_dbfs`, so changing the mask changes this probe's
input and not its arithmetic.

Read the plateau for free: past the plane count where every legal price clears the cutoff the loss
goes to zero and the budget curve comes back flat. That flatness is not an insensitive model, it
is this file with its legs cut off, and telling the two apart is the point of the probe.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rsc3_codec as r3
import rsc3_encode as re_
from rate_curve import read_wav

N2 = 4096
MAXB = r3.MAX_BITS_PER_COEF
STEP = 6.02
BITS = np.arange(1, MAXB + 1)
SHIFT = (0.0, 6.0, 20.0, 50.0)
FIXTURES = ("_cat15hf.wav", "_soup15.wav", "_cat15.wav")
BUDGETS = (16, 64, 256, 1024, 4096)


def prices(thr, adb, edges):
    """The frame's price table in the encoder's own arithmetic: band level floored by the
    threshold, one step per bit, with the legality test applied. -inf is not for sale."""
    S = np.maximum(r3._band_level_db(adb, edges), thr)[:, None, :, None]
    A = adb[:, None, :, None]
    T = thr[:, None, :, None]
    lvl = S - STEP * (BITS[None, None, None, :] - 1.0)
    return np.where((T < lvl) & (A > T), lvl, -np.inf).reshape(thr.shape[0], -1)


def bought(flat, budget, ncoefs):
    """How many planes the rank cut actually buys at this budget."""
    j = min(int(budget), ncoefs * MAXB - 1)
    return np.sum(flat > -np.partition(-flat, j, axis=1)[:, j][:, None], axis=1)


def main():
    for wav in FIXTURES:
        if not os.path.exists(wav):
            print(f"== {wav}: missing, skipped")
            continue
        x, sr = read_wav(wav, 15.0)
        adb = 20 * np.log10(np.maximum(np.abs(r3.amplitude(r3.analyse(x[:, 0], N2)[0], N2)), 1e-30))
        nfr, nc = adb.shape
        thr = np.atleast_2d(r3.threshold_dbfs(adb, sr, nc, psycho="erb"))
        # One geometry per budget, from the same rule the writer used. A probe that keeps its own
        # copy of auto_width is how a probe ends up measuring a codec that no longer exists.
        edge = {b: re_.geometry(N2, sr, re_.auto_width(b), erb=True)[0] for b in BUDGETS}
        flat = {(sh, b): prices(thr + sh, adb, edge[b]) for sh in SHIFT for b in BUDGETS}
        print(f"== {wav}  {nfr} frames x {nc} bins   threshold is mask_db_erb")
        for sh in SHIFT:
            legal = 100 * np.mean(np.isfinite(flat[(sh, max(BUDGETS))]))
            loss = {b: np.mean(np.maximum(bought(flat[(0.0, b)], b, nc)
                                          - bought(flat[(sh, b)], b, nc), 0.0)) for b in BUDGETS}
            print(f"   +{sh:5.0f} dB: {legal:5.1f}% of prices legal   planes per frame lost:"
                  + "".join(f" {b}b/f={loss[b]:6.1f}" for b in BUDGETS), flush=True)
        print()


if __name__ == "__main__":
    main()
