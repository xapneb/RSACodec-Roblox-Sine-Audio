"""Prove the ruler did not move when the model did.

`audible_db` scores a residual against the threshold of the *original*, which it recomputes through
`threshold_dbfs(..., psycho=True)`. That is the bin path, so an encoder-side change that only
touches the erb branch cannot reach the instrument - but a dB column comparing two trees is worth
nothing if the change quietly moved the thing measuring it, so this checks rather than assumes.

Three thresholds come back from each tree, in the same order, as raw doubles: bin, blind, erb. The
claim is that the first two are bit-identical across the trees and that only the third differs -
if the bin path moved too, every quality number this script's neighbours print is suspect.

The bin arm has a second purpose: it is floored at `QUIET_FLOOR_DBFS`, so its minimum sitting at
that floor is the evidence that a frame with nothing in it still has no legal bins. That is not
this change's job to establish, but it is cheap to show while the trees are both here.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CUR = os.environ.get("RSC_CUR", HERE)
PREV = os.environ.get("RSC_PREV", os.path.join(os.environ.get("TEMP", ""), "opencode", "ath-gone",
                                               "rsc3_prototype"))
N2 = 4096

# Run in the tree's own directory against that tree's own module, so nothing is patched and the
# only difference between the two numbers is the code that produced them.
SRC = """
import sys, os
sys.path.insert(0, r"%s")
import numpy as np, rsc3_codec as r3
from rate_curve import read_wav
x, sr = read_wav(os.path.abspath(r"%s"), 15.0)
A = r3.amplitude(r3.analyse(x[:, 0], 4096)[0], 4096)
adb = 20 * np.log10(np.maximum(np.abs(A), 1e-30))
out = [np.ravel(r3.threshold_dbfs(adb, sr, adb.shape[1], psycho=p))
       for p in (True, False, "erb")]
sys.stdout.buffer.write(np.stack(out).astype(np.float64).tobytes())
"""


def run(tree, wav):
    r = subprocess.run([sys.executable, "-c", SRC % (tree, wav)], cwd=tree,
                       capture_output=True)
    if r.returncode:
        raise RuntimeError((r.stderr or b"")[-400:].decode("utf-8", "replace"))
    return r.stdout


def main():
    import numpy as np
    if not os.path.isdir(PREV):
        sys.exit(f"no before-tree at {PREV}: git worktree add it, this script compares trees and "
                 f"does not invent one")
    wav = sys.argv[1] if len(sys.argv) > 1 else "_cat15hf.wav"
    if not os.path.isabs(wav):
        # Both trees must read the same file, and one of them is not this directory, so a path that
        # only makes sense from here has to be made absolute before it is handed to a subprocess.
        wav = os.path.join(CUR, wav)
    if not os.path.exists(wav):
        sys.exit(f"no fixture {wav}")
    print(f"before-tree {PREV}\nafter-tree  {CUR}\nfixture     {wav}\n")
    x, sr = run(CUR, wav), run(PREV, wav)
    if len(x) != len(sr):
        sys.exit("the two trees returned different sizes: the model did not just change, it broke")
    N = len(x) // 3
    cur = [np.frombuffer(x[i * N:(i + 1) * N], np.float64) for i in range(3)]
    pre = [np.frombuffer(sr[i * N:(i + 1) * N], np.float64) for i in range(3)]
    names = ("bin path (the ruler)", "blind arm", "erb arm")
    ok = True
    for n, a, b in zip(names, cur, pre):
        same = np.array_equal(a, b)
        print(f"{n:22} equal across trees: {str(same):5}   max abs diff "
              f"{np.abs(a - b).max():.3e}   min {a.min():8.1f} dBFS")
        ok = ok and (same if "ruler" in n or n.startswith("blind") else not same)
    print(f"\nbin arm floored so silence stays illegal: {cur[0].min() <= -119.9}")
    print(f"only the erb arm moved: {ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
