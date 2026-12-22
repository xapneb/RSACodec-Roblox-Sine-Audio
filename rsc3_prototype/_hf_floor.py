"""Is the high-frequency error table measuring hearing, or is it measuring the floor?

`hf_audit.py` prints one column that decides where to spend: `eff`, audible error share over bits
share. It is the instrument that says whether the high-frequency deficit is an allocation problem or
a mask problem. Its problem is that the ruler it scores against is `threshold_dbfs`, and the census
(`_dead_signal.py`) already measured that in the region under discussion that value is usually
`QUIET_FLOOR_DBFS`: 57% of `_cat15hf` band-frames and 82% of `_soup15` above 14 kHz. A residual
scored against a constant is scored fully audible, always, so the numerator of `eff` is inflated
where the mask is absent, and the ratio reads "high bands overpay" using a number that came from the
codec's own silence.

So this splits the same column instead of replacing it. Each coefficient's error is charged by
whether that bin's own threshold was a measurement or the floor:

  auderr %     as `hf_audit` prints it, for comparison
  masked %     of that, where a masker actually reached the bin
  floored %    of that, where no masker reached - the part the constant decided
  eff / eff*   both versions of the ratio, so one row shows the size of the artifact

If `eff` above 12 kHz falls toward 1 once the floored half is removed, the case for spending more
there was never about damage per bit, and the honest answer is that the region needs a rule and not
a retune. If it stays high, the artifact is small and `hf_audit` was right.

It runs the arm the encoder actually runs: `allocate` on the coding grid, one channel, no fill and no
shape, which is what that means and is said so no one reads a rate into these rows. It is not
rate-matched either, so the ladder is walked rather than one budget picked.

Usage:  python _hf_floor.py [SRC ...] [--ladder 16,64,256,1024] [--sr 48000] [--n2 4096]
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


def run(x, sr, n2, budget):
    """(bits, signal, error, audible-where-masked, audible-where-floored) summed per group."""
    X, _ = r3.analyse(np.ascontiguousarray(x, np.float64), n2)
    A = r3.amplitude(X, n2)
    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    bits = r3.allocate(A, sr, budget, psycho=True)
    thr = np.asarray(r3.threshold_dbfs(A_db, sr, A.shape[1], psycho=True), np.float64)
    y = r3.synthesise(r3.quantise(A, bits) * (n2 / 4.0), n2, len(x))
    E = r3.amplitude(r3.analyse(y - x, n2)[0], n2) ** 2

    sl = slice(3, A.shape[0] - 1)
    freqs = np.arange(A.shape[1]) * sr / n2
    floored = thr <= r3.QUIET_FLOOR_DBFS + 1e-9
    tp = 10.0 ** (thr / 10.0)
    out = {}
    for (name, lo, hi), w in zip(GROUPS, WIDTHS):
        cols = (freqs >= lo) & (freqs < hi)
        b_ = bits[sl][:, cols].astype(np.float64)
        e_ = E[sl][:, cols]
        aud = np.maximum(0.0, e_ - tp[sl][:, cols])
        fl = floored[sl][:, cols]
        out[name] = (float(b_.sum()), float((A[sl][:, cols] ** 2).sum()), float(e_.sum()),
                     float(aud[~fl].sum()), float(aud[fl].sum()), w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav"])
    ap.add_argument("--ladder", default="16,64,256,1024")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--n2", type=int, default=4096)
    args = ap.parse_args()

    for path in args.src:
        x = librosa.load(path, sr=args.sr, mono=True)[0]
        nfr = max(len(x) / args.n2 - 6.0, 1.0)
        print(f"\n== {os.path.basename(path)}  {len(x)/args.sr:.1f} s @ {args.sr/1000:.0f} kHz   "
              f"one channel, no fill, no ms   grid {args.n2}")
        for budget in [int(v) for v in args.ladder.split(",")]:
            acc = run(x, args.sr, args.n2, budget)
            tot = np.array([sum(acc[g][i] for g, _, _ in GROUPS) for i in range(5)])
            print(f"   budget {budget:5d} b/f")
            print(f"      {'group':>8} {'bits %':>7} {'sig %':>7} {'err %':>7} {'auderr %':>9} "
                  f"{'masked':>7} {'floored':>8} {'eff':>6} {'eff*':>6} {'bits/kHz':>9}")
            for g, lo, hi in GROUPS:
                b, s, e, am, af, w = acc[g]
                aud = am + af
                tot_aud = tot[3] + tot[4]
                # A group that was given no bits has no ratio: dividing by zero reads as a number.
                if b < 1.0:
                    eff = effs = None
                else:
                    eff = (aud / b) / max(tot_aud, 1e-300) * tot[0]
                    effs = (am / b) / max(tot_aud, 1e-300) * tot[0]
                print(f"      {g:>8} {100.0*b/max(tot[0],1e-300):6.1f} "
                      f"{100.0*s/max(tot[1],1e-300):6.1f} {100.0*e/max(tot[2],1e-300):6.1f} "
                      f"{100.0*aud/max(tot_aud,1e-300):8.1f} "
                      f"{100.0*am/max(aud,1e-300):6.1f} {100.0*af/max(aud,1e-300):7.1f} "
                      f"{'  -  ' if eff is None else f'{eff:5.2f}'} "
                      f"{'  -  ' if effs is None else f'{effs:5.2f}'} {b/(w/1e3)/nfr:9.1f}")


if __name__ == "__main__":
    main()
