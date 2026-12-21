"""One change, two trees, equal bits and equal planes.

The encoder is deterministic and reads its model from a module, so the honest way to A/B an
encoder-side change is two checkouts rather than a monkeypatch that dies at the process boundary.
This walks the same fixtures through both at equal `--budget`, then asks the question the equal-
budget column cannot answer: what does the change cost *at the other arm's bitrate*?

Equal budget is not equal cost. Above the plateau - the plane count where every legal bit is
bought, so rate stops depending on the budget - a model change moves the rate, and a dB gain read
there is half bits. So the bisection matches the plane count to the other arm's byte length and
reports both numbers. It is generous to the new arm by a tenth of a percent, which is stated.

Both trees must be the same codec apart from the change under test, and the before-tree has to be
reachable as a commit: `git worktree add ../somewhere HEAD` is how it gets made. Fixtures are the
ones git keeps out, and a missing fixture is a missing number, not a zero.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rsc3_codec as r3
from rate_curve import audible_db, read_wav

N2 = 4096
CUR = os.path.dirname(os.path.abspath(__file__))
PREV = os.environ.get("RSC_PREV", os.path.join(os.environ.get("TEMP", ""), "opencode", "ath-gone",
                                               "rsc3_prototype"))
FIX = ("_cat15hf.wav", "_soup15.wav", "_cat15.wav")
BUDGETS = (16, 64, 256, 1024)
FLAGS = ["--no-ms", "--erb-bands", "--erb-mask"]


def run(tree, wav, budget, tag):
    out = os.path.join(CUR, f"_ab{tag}.rsc3")
    dec = os.path.join(CUR, f"_ab{tag}.wav")
    for cmd in ([sys.executable, "rsc3_encode.py", os.path.abspath(wav), "-o", out,
                 "--budget", str(budget)] + FLAGS,
                [sys.executable, "rsc3_decode.py", out, "-o", dec]):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=tree)
        if r.returncode:
            raise RuntimeError((r.stdout + r.stderr)[-300:])
    blob = open(out, "rb").read()
    x, sr = read_wav(os.path.abspath(wav), 15.0)
    y, _ = read_wav(dec, 15.0)
    ae = agg = 0.0
    nc = r3.amplitude(r3.analyse(x[:, 0], N2)[0], N2).shape[1]
    for c in range(x.shape[1]):
        adb = 20 * np.log10(np.maximum(np.abs(r3.amplitude(r3.analyse(x[:, c], N2)[0], N2)), 1e-30))
        a, s = audible_db(adb, y[:x.shape[0], c] - x[:x.shape[0], c], sr, nc)
        ae += a
        agg += s
    os.remove(out)
    os.remove(dec)
    return len(blob) * 8 / (x.shape[0] / sr) / 1000.0, 10 * np.log10(agg / max(ae, 1e-300)), blob


def main():
    if not os.path.isdir(PREV):
        sys.exit(f"no before-tree at {PREV}: git worktree add it at the commit you are comparing to")
    print(f"before-tree {PREV}")
    print(f"after-tree  {CUR}")
    for wav in FIX:
        if not os.path.exists(wav):
            print(f"== {wav}: missing, skipped")
            continue
        print(f"== {wav}   before (HEAD) vs after (working tree)")
        for b in BUDGETS:
            r_a, d_a, b_a = run(CUR, wav, b, "_a")
            r_b, d_b, b_b = run(PREV, wav, b, "_b")
            verdict = ("identical" if b_a == b_b else
                       (f"{sum(x != y for x, y in zip(b_a, b_b))} B differ, same size"
                        if len(b_a) == len(b_b) else f"{len(b_b)} -> {len(b_a)} B"))
            print(f"   budget {b:>5}: before {r_b:8.2f}k {d_b:6.2f} dB   after {r_a:8.2f}k "
                  f"{d_a:6.2f} dB   {verdict}", flush=True)
        base_rate, base_db, _ = run(PREV, wav, 1024, "_h")
        lo, hi = 8, 1024
        if run(CUR, wav, lo, "_l")[0] <= base_rate:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if run(CUR, wav, mid, "_m")[0] <= base_rate:
                    lo = mid
                else:
                    hi = mid
            rate, db, _ = run(CUR, wav, lo, "_r")
            print(f"   matched: after @ {lo:>5} b/f = {rate:7.2f}k ({100 * rate / base_rate:5.1f}% "
                  f"of before) {db:6.2f} dB  vs before {base_db:6.2f} dB   "
                  f"{'+' if db - base_db >= 0 else ''}{db - base_db:.2f} dB", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
