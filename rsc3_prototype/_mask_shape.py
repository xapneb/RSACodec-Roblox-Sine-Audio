"""Does a mask SHAPE change the encoder's decision, and is it worth an encode to find out?

Three questions about the shape of the masking curve rather than its strength: whether the skirt
depends on the masker's level, whether it depends on where the masker sits, and whether the band
being masked matters on its own side - and a fourth about time, whether a loud frame keeps masking
after it ends.

They are shape questions and not strength ones, and the distinction is what makes them worth
running. A uniform shift of the mask was measured to do nothing: in a rate-limited frame the rank
cut decides the spending, and the mask only says which bins are allowed to exist. A shape change is
different in kind, because it moves which prices exist at all. That is a hypothesis, and the cheap
test of it is the decision, not a file.

Stage one is arithmetic and costs no encode. For each dial: how far the threshold moves, where, and
whether the allocator changes its mind about a single coefficient. A dial that moves the threshold
everywhere and the decision nowhere is closed by this script and gets no encoding time.

Stage two is rate-matched quality, and it runs only for a dial that moved the decision at all. Which
path each dial belongs to is stated in the output and is not decoration: the bin model writes its
skirt as a cumulative sum because a kernel linear in ERB-rate distance is rank-1 (`mask_db`), and a
slope that varies by masker is not rank-1, so the three simultaneous dials are not expressible there
without giving up that speedup. They live on the band model, which is what `--erb-mask` selects, and
which is not what ships. The temporal dial has no such restriction and moves both paths, so its row
is the one a file can change over.

Both arms go through the same budget ladder and the comparison is read at matched kbit/s, because
equal budget is not equal rate: a dial that closes bins hands bits back, and an arm that reads
better while writing a bigger file has told you nothing.

Usage:  python _mask_shape.py [SRC ...] [--stage1-only] [--ladder 16,64,256,1024] [--at 24]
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
SR = 48000
WIDTH = 32
REGIONS = ((2e3, 4e3, "2-4k"), (4e3, 8e3, "4-8k"), (8e3, 14e3, "8-14k"), (14e3, 2.4e4, "14-24k"))
# Everything the dial machinery reads, so a run always puts it back.
DIALS = ("SLOPE_LEVEL_DB", "SLOPE_CF_DB", "PROBE_FLAT_DB", "FORWARD_MASK_DB", "FORWARD_DECAY_DB")


def set_dials(dial):
    for k in DIALS:
        setattr(r3, k, float(dial.get(k, 0.0)))


def arms(psycho):
    """Every dial, on every path.

    The signed ones are listed twice, once each way. A dial is a question here and not a claim, and
    which direction it pays in is exactly the part that has never been measured.

    Nothing is filtered by path. The simultaneous dials only ever reach the band model, and listing
    them on the bin path too is what makes that visible as a line that says so, rather than as an
    absent line that a reader has to guess the meaning of.
    """
    out = []
    for key, tag, val in (("SLOPE_LEVEL_DB", "level slope", 0.15),
                          ("SLOPE_CF_DB", "place slope", 0.6),
                          ("PROBE_FLAT_DB", "probe flatness", 2.0)):
        for s in (+1.0, -1.0):
            out.append((f"{tag} {s * val:+.2f}", {key: s * val}))
    for amount, decay in ((3.0, 2.0), (6.0, 1.5), (3.0, 0.5)):
        out.append((f"forward {amount:.0f} dB over {decay:.1f} per hop",
                    {"FORWARD_MASK_DB": amount, "FORWARD_DECAY_DB": decay}))
    return out


def decision_diff(thr_a, thr_b, A, A_db, edges, budget):
    """Whether the allocator changes its mind, counted in the container's own units.

    Two calls to `allocate`, same geometry, two thresholds. Coefficients are the right unit because
    a band's depth is bought one plane at a time, so a coefficient that moved is a plane that
    moved. The sign is which way the frame's spending went, which says whether the dial is buying
    bits or taking them, and is the number that decides whether stage two is worth running.
    """
    a = r3.allocate(A, SR, budget, psycho=True, A_db=A_db, thr=thr_a, edges=edges)
    b = r3.allocate(A, SR, budget, psycho=True, A_db=A_db, thr=thr_b, edges=edges)
    moved = a != b
    if not moved.any():
        return 0.0, 0.0, 0.0
    return (float(moved.mean()) * 100,
            float(np.abs(b - a).sum()) / max(float(a.sum()), 1e-300) * 100,
            float(np.sign((b - a)[moved]).mean()))


def arm(x, sr, budgets, dial, score_mask, psycho=True):
    """One arm's rate/quality curve, through the container, scored against a mask that is not its own.

    This is `rate_curve.curve` with two differences, and both are the reason it is here and not
    there. The dial is set only while the encoder runs, so the container's decisions are the arm's
    and the ruler's are not. And the audible column is scored against the `score_mask` handed in,
    because `audible_db` recomputes the threshold from whatever the module answers at the time -
    leave a dial set while it runs and the arm is graded by the change it is being asked about.
    """
    set_dials(dial)
    dur = x.shape[0] / sr
    nfr = r3.amplitude(r3.analyse(x[:, 0], N2)[0], N2).shape[0]
    A_all = [r3.amplitude(r3.analyse(x[:, c], N2)[0], N2) for c in range(x.shape[1])]
    A_db_all = [20.0 * np.log10(np.maximum(np.abs(a), 1e-30)) for a in A_all]
    rows = []
    for b in budgets:
        bits = 0
        err = err_fit = sig = aud_e = aud_s = 0.0
        for c, A in enumerate(A_all):
            p, rec = enc.encode_channel(A, sr, b, psycho=psycho, fill=True, mode="safe")
            bits += len(p) * 8
            y = r3.synthesise(rec * (N2 / 4.0), N2, x.shape[0])
            E = r3.amplitude(r3.analyse(y - x[:, c], N2)[0], N2) ** 2
            sl = slice(3, min(int(E.shape[0]), int(A_db_all[c].shape[0]), int(nfr)) - 1)
            aud_e += float(np.maximum(0.0, E[sl] - 10.0 ** (0.1 * score_mask[sl])).sum())
            aud_s += float((10.0 ** (0.1 * A_db_all[c][sl])).sum())
            lo = 3 * N2
            a, d = x[lo:-N2, c], y[lo:-N2]
            g = float(np.dot(a, d)) / max(float(np.dot(d, d)), 1e-300)
            sig += float(np.mean(a * a))
            err += float(np.mean((a - d) ** 2))
            err_fit += float(np.mean((a - g * d) ** 2))
        kbps = bits / dur / 1000.0
        rows.append((b, bits / nfr, kbps / x.shape[1],
                     10.0 * math.log10(sig / max(err, 1e-300)),
                     10.0 * math.log10(sig / max(err_fit, 1e-300)),
                     -10.0 * math.log10(max(aud_e, 1e-300) / max(aud_s, 1e-300))))
    set_dials({})
    return rows


def read_at(rows, kbit):
    """The arm's rulers at a pinned rate, read off its own curve.

    Linear in log-rate between the two brackets the rate falls in, which is the shape a rate/quality
    curve has and not a guess. Outside the brackets this returns None rather than extrapolating,
    because an arm that never reached the rate has no number to read there.

    Both columns are returned rather than only the fitted one. A dial whose whole argument is that
    some error is now hidden has to be shown against the ruler that cannot be paid off by putting
    noise under a mask, and that is `audible`: it scores the residual against the mask of the
    ORIGINAL, so a win on plain ES that lands error above the original's mask shows up as a loss.
    """
    x = np.log10(np.array([r[2] for r in rows]))
    fit = np.array([r[4] for r in rows])
    aud = np.array([r[5] for r in rows])
    k = float(np.log10(kbit))
    if not (x.min() <= k <= x.max()):
        return None
    j = min(max(int(np.searchsorted(x, k)), 1), len(x) - 1)
    w = (k - x[j - 1]) / max(x[j] - x[j - 1], 1e-12)
    return (float(fit[j - 1] * (1.0 - w) + fit[j] * w),
            float(aud[j - 1] * (1.0 - w) + aud[j] * w))


def stage_one(name, A, A_db, hz, edges):
    """Screen every dial: threshold moved, decision moved, and on which path."""
    live = {}
    nfr, nc = A.shape
    print(f"\n== {name}  {nfr} frames x {nc} bins  {WIDTH}-bin bands  --no-ms, one channel")
    for mode, psycho in (("bin", True), ("erb", "erb")):
        base = np.atleast_2d(r3.threshold_dbfs(A_db, SR, nc, psycho=psycho))
        print(f"   {mode} path   threshold median {float(np.median(base)):7.1f} dBFS   "
              f"min {float(base.min()):7.1f}")
        for tag, dial in arms(psycho):
            set_dials(dial)
            got = np.atleast_2d(r3.threshold_dbfs(A_db, SR, nc, psycho=psycho))
            d = got - base
            moved = np.abs(d) > 0.01
            if not moved.any():
                print(f"      {tag:34s} moves nothing on this path")
                continue
            pct, planes, dirn = decision_diff(base, got, A, A_db, edges, 256)
            by = "  ".join(f"{lab} {float(np.mean(moved[:, (hz >= lo) & (hz < hi)])) * 100:3.0f}%"
                           for lo, hi, lab in REGIONS)
            verdict = ("closed: the decision never moves" if pct < 0.02 else
                       "decision moves, screen for stage two" if pct < 5 else
                       "the decision moves everywhere, which is a different problem")
            print(f"      {tag:34s} thr {float(np.median(d[moved])):6.2f} dB median over "
                  f"{float(moved.mean()) * 100:5.1f}% of bins   decision {pct:5.2f}% of coefs, "
                  f"planes {planes:5.1f}% {'+' if dirn >= 0 else '-'}   {verdict}\n"
                  f"      {'':34s} where it moves   {by}", flush=True)
            # Keyed by path as well as label, because the temporal dial is on both paths and a
            # dictionary keyed on the label alone loses which one a run came from.
            live[(mode, tag)] = (dial, mode, pct)
        set_dials({})
    return live


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav", "_soup15.wav"])
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--ladder", default="16,64,256,1024")
    ap.add_argument("--at", type=float, default=24.0, help="kbit/s both arms are read at")
    a = ap.parse_args()
    ladder = [int(b) for b in a.ladder.split(",")]
    for name in a.src:
        path = name if os.path.isabs(name) else os.path.join(HERE, name)
        if not os.path.exists(path):
            print(f"{name}: missing, skipped")
            continue
        x, _ = librosa.load(path, sr=SR, mono=True)
        x = np.ascontiguousarray(np.asarray(x, np.float64))
        A = r3.amplitude(r3.analyse(x, N2)[0], N2)
        nc = A.shape[1]
        A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
        hz = np.arange(nc) * float(SR) / (2 * nc)
        live = stage_one(os.path.basename(name), A, A_db, hz, r3.band_edges(nc, WIDTH))
        if a.stage1_only:
            continue
        worth = [(m, dial, tag) for (m, tag), (dial, _mode, pct) in live.items() if pct >= 0.02]
        if not worth:
            print("\n   stage two: no dial moved a decision, so nothing is encoded")
            continue
        print(f"\n   stage two, both arms through the container, read at {a.at:.0f} kbit/s. The bin "
              f"path is what\n   ships; the erb rows are the same dials on the opt-in mask, which is "
              "the only place they\n   can be reached at all.")
        # The ruler is pinned to the off arm's mask and never moved. `audible_db` scores the
        # residual against whatever `threshold_dbfs` answers at the time it runs, so scoring an arm
        # while its own dial is set grades the change with the change - which is exactly what
        # `psy_audit.py` says not to do, and it flatters a dial whose claim is that more error is
        # now hidden.
        set_dials({})
        score = {"bin": np.atleast_2d(r3.threshold_dbfs(A_db, SR, nc, psycho=True)),
                 "erb": np.atleast_2d(r3.threshold_dbfs(A_db, SR, nc, psycho="erb"))}
        base = {m: arm(x[:, None], SR, ladder, {}, score[m], psycho=(True if m == "bin" else "erb"))
                for m in ("bin", "erb")}
        for mode, dial, tag in worth:
            rows_on = arm(x[:, None], SR, ladder, dial, score[mode],
                          psycho=(True if mode == "bin" else "erb"))
            both = [read_at(base[mode], a.at), read_at(rows_on, a.at)]
            if any(b is None for b in both):
                print(f"      {mode} {tag:30s} an arm never reached {a.at:.0f} kbit/s on this ladder")
                continue
            (fit_o, aud_o), (fit_n, aud_n) = both
            print(f"      {mode} {tag:30s} gain-fitted ES {fit_o:6.2f} off  {fit_n:6.2f} on "
                  f"{'+' if fit_n >= fit_o else '-'}{abs(fit_n - fit_o):5.2f}   audible "
                  f"{aud_o:6.2f} off  {aud_n:6.2f} on {'+' if aud_n >= aud_o else '-'}"
                  f"{abs(aud_n - aud_o):5.2f}  dB, both rulers at the same rate", flush=True)
    print("\n   ES is gain-fitted, so a coherent level offset is not charged as error. A dial that "
          "wins\n   here and loses in the listening test is still a loss, and this does not settle "
          "that.")


if __name__ == "__main__":
    main()
