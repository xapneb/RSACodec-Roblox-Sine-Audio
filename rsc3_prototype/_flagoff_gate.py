"""The gate for a change the decoder never sees: mask off, and nothing may differ.

`--erb-mask` is what routes the threshold through the band model, so with it off an encoder-side
mask change has nowhere to land. That is the claim, and a claim about bytes is worth a script and
not a paragraph: this walks fixtures against a second checkout and exits nonzero if one cell
differs.

Nothing is patched, because nothing should need patching - the two trees are the whole experiment.
A gate that rewrites the file under test to make itself pass is how a byte-identity check stops
meaning anything, which is why the version of this script that set module constants is gone.

The flag is off in every cell on purpose, but `--erb-bands` stays on: leaving it off would only
exercise the flat grid, and the ERB geometry is what the mask change is expected to touch.
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CUR = os.path.dirname(os.path.abspath(__file__))
PREV = os.environ.get("RSC_PREV", os.path.join(os.environ.get("TEMP", ""), "opencode", "ath-gone",
                                               "rsc3_prototype"))
FIX = ("_cat15hf.wav", "_cat15.wav", "_soup15.wav")
BUDGETS = (16, 64, 256, 1024, 4096)


def blob_of(tree, wav, budget, tag):
    out = os.path.join(CUR, f"_fo{tag}.rsc3")
    dec = os.path.join(CUR, f"_fo{tag}.wav")
    for cmd in ([sys.executable, "rsc3_encode.py", os.path.abspath(wav), "-o", out,
                 "--budget", str(budget), "--no-ms", "--erb-bands"],
                [sys.executable, "rsc3_decode.py", out, "-o", dec]):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=tree)
        if r.returncode:
            raise RuntimeError((r.stdout + r.stderr)[-300:])
    blob = open(out, "rb").read()
    os.remove(out)
    os.remove(dec)
    return blob


def main():
    if not os.path.isdir(PREV):
        sys.exit(f"no before-tree at {PREV}: git worktree add it, this gate compares trees and "
                 f"does not invent one")
    bad = []
    for wav in FIX:
        for b in BUDGETS:
            now = blob_of(CUR, wav, b, "_a")
            was = blob_of(PREV, wav, b, "_b")
            if now != was:
                bad.append((wav, b, len(was), len(now)))
            print(f"  {wav:<13} budget {b:>5}   {'identical' if now == was else 'DIFFERS'}",
                  flush=True)
    print(f"\nmask off: {len(bad)} of {len(FIX) * len(BUDGETS)} cells differ")
    for wav, b, a, c in bad:
        print(f"   {wav} @ {b} b/f: {a} -> {c} bytes")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
