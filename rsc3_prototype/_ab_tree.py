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
from _trees import prev_tree

N2 = 4096
CUR = os.path.dirname(os.path.abspath(__file__))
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
    # The level, on the samples the decoder wrote, not on what the file claims. The dB column above
    # is pooled against signal power, so an artifact that lives where the source was silent is
    # diluted by the loud material elsewhere and a bad arm can score well. Measured here: _cat15
    # with the empty-band bug shipped a half-scale tone in its opening and read 4 dB better than a
    # tree that wrote silence there. So no column of this table may be quoted without this one.
    m = np.abs(y).max(axis=1) if y.ndim > 1 else np.abs(y)
    head = int(max(sr // 10, 1))
    rate = len(blob) * 8 / (x.shape[0] / sr) / 1000.0
    pk = 20 * np.log10(max(m.max(), 1e-12))
    hd = 20 * np.log10(max(m[:head].max(), 1e-12))
    src = 20 * np.log10(max(np.abs(x[:head]).max(), 1e-12))
    over = hd - src if src > -239 else hd
    lvl = (f"peak {pk:+6.1f}dBFS  opening "
           + (f"{over:+5.1f} dB over source" if src > -239 else f"{hd:+6.1f}dBFS in silence"))
    return rate, 10 * np.log10(agg / max(ae, 1e-300)), blob, lvl


def main():
    prev = prev_tree(os.environ.get("RSC_PREV"))
    print(f"after-tree  {CUR}")
    for wav in FIX:
        if not os.path.exists(wav):
            print(f"== {wav}: missing, skipped")
            continue
        print(f"== {wav}   before vs after (working tree)")
        print(f"   the dB column is audible_db, pooled against signal power: it can be fooled by"
              f" an artifact in a quiet passage, so the level column is what says whether the"
              f" number means anything")
        for b in BUDGETS:
            r_a, d_a, b_a, l_a = run(CUR, wav, b, "_a")
            r_b, d_b, b_b, l_b = run(prev, wav, b, "_b")
            verdict = ("identical" if b_a == b_b else
                       (f"{sum(x != y for x, y in zip(b_a, b_b))} B differ, same size"
                        if len(b_a) == len(b_b) else f"{len(b_b)} -> {len(b_a)} B"))
            print(f"   budget {b:>5}: before {r_b:8.2f}k {d_b:6.2f} dB  {l_b}"
                  f"\n              after {r_a:8.2f}k {d_a:6.2f} dB  {l_a}   {verdict}", flush=True)
        base_rate, base_db, _, base_lev = run(prev, wav, 1024, "_h")
        lo, hi = 8, 1024
        if run(CUR, wav, lo, "_l")[0] <= base_rate:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if run(CUR, wav, mid, "_m")[0] <= base_rate:
                    lo = mid
                else:
                    hi = mid
            rate, db, _, lev = run(CUR, wav, lo, "_r")
            print(f"   matched: after @ {lo:>5} b/f = {rate:7.2f}k ({100 * rate / base_rate:5.1f}% "
                  f"of before) {db:6.2f} dB  {lev}\n            before {base_db:6.2f} dB  "
                  f"{base_lev}   "
                  f"{'+' if db - base_db >= 0 else ''}{db - base_db:.2f} dB", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
