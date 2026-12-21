"""Why six ceilings write one file: the threshold gates, the waterfill spends.

`_price_chunk` decides what *may* be bought, as `legal = (thr < level) & (A > thr)`.
`bits_from_prices` then takes the frame's `budget` highest prices. Lowering the floor converts a
bin from illegal to legal - that is all it does on its own. Newly legal is also newly *bought*
only if the bin's price, its band level minus one step, clears the frame's cutoff. Content at
-55 dBFS prices at -55 dB, and a frame spending 64 planes cuts off far above that, so on most
material a floor that moves by 30 dB writes nothing.

Run inside the real path: geometry from `geometry`, band levels from `_band_level_db`, the capped
arms by patching `ATH_FIT_CEIL` and calling `ath_dbfs` itself. Only the held-16 kHz arm is written
out, because that curve left the codebase at `ecd16d3` and there is no other way to ask it. It is
the before-tree, and this is the difference between "measured" and "read out of a worktree".

Fixtures here are the ones git keeps out: `cat15hf` is what makes this answer at all, and
`_make_bright.py` rebuilds it. A missing fixture is a missing number, not a zero.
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
FIXTURES = ("_cat15hf.wav", "_cat15.wav", "_soup15.wav")
ARMS = ("held16", "cap12", "unheld")
CEIL = {"cap12": 12.0, "unheld": None}


def threshold(kind, n_coefs, sr, spl_ref=96.0):
    """The floor one arm would have used. `cap32` and the rest of the ceiling ladder are the same
    call with a different constant, which is the point of putting the cap in the curve."""
    if kind == "held16":
        k = np.minimum(np.maximum(np.arange(n_coefs) * sr / (2 * n_coefs), 20.0) / 1000.0, 16.0)
        return (3.64 * k ** -0.8 - 6.5 * np.exp(-0.6 * (k - 3.3) ** 2) + 1e-3 * k ** 4) - spl_ref
    keep = r3.ATH_FIT_CEIL
    r3.ATH_FIT_CEIL = CEIL[kind]
    try:
        return r3.ath_dbfs(n_coefs, sr, spl_ref=spl_ref)
    finally:
        r3.ATH_FIT_CEIL = keep


def prices(thr, adb, edges):
    """The frame's price table, in the encoder's arithmetic: band level floored by the threshold,
    minus one step per bit, with the legality test applied. -inf is "not buyable"."""
    S = np.maximum(r3._band_level_db(adb, edges), thr)[:, None, :, None]
    A = adb[:, None, :, None]
    T = thr[:, None, :, None]
    lvl = S - STEP * (BITS[None, None, None, :] - 1.0)
    return np.where((T < lvl) & (A > T), lvl, -np.inf)


def main():
    for wav in FIXTURES:
        if not os.path.exists(wav):
            print(f"== {wav}: missing, skipped (this probe measures, it does not substitute)")
            continue
        x, sr = read_wav(wav, 15.0)
        adb = 20 * np.log10(np.maximum(np.abs(r3.amplitude(r3.analyse(x[:, 0], N2)[0], N2)), 1e-30))
        nfr, nc = adb.shape
        hz = np.arange(nc) * sr / (2 * nc)
        hi = hz > 10000
        print(f"== {wav}  {nfr} frames x {nc} bins, {100 * np.mean(hi):.0f}% of bins past 10 kHz")
        for B in (16, 64, 256, 1024, 4096, 16384):
            edges, _ = re_.geometry(N2, sr, re_.auto_width(B), erb=True)
            flat = {}
            cut = {}
            best = {}
            for kind in ARMS:
                thr = np.tile(threshold(kind, nc, sr), (nfr, 1))
                f = prices(thr, adb, edges).reshape(nfr, -1)
                flat[kind] = f
                j = min(B, nc * MAXB - 1)
                cut[kind] = -np.partition(-f, j, axis=1)[:, j]
                best[kind] = f.reshape(nfr, nc, MAXB).max(axis=2)
            newly = (best["held16"] == -np.inf) & (best["cap12"] > -np.inf)
            bought = newly & (best["cap12"] > cut["cap12"][:, None])
            spent = {k: int(np.sum((best[k] > cut[k][:, None]) & np.isfinite(best[k]) & hi[None, :]))
                     for k in ARMS}
            print(f"   budget {B:>6}: cutoff {float(np.median(cut['cap12'])):7.1f} dB | newly legal "
                  f"past 10k {100 * np.mean(newly[:, hi]):5.1f}% | of those bought "
                  f"{100 * np.mean(bought[:, hi]) if newly[:, hi].any() else 0:5.2f}% "
                  f"({int(np.sum(bought)):>7} bin-frames) | spends past 10k: held "
                  f"{spent['held16']:>8} cap12 {spent['cap12']:>8} unheld {spent['unheld']:>8}")
        print()


if __name__ == "__main__":
    main()
