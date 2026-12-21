"""The flag-off half of the gate, run alone and printed in full.

`--erb-mask` is the only reason `ath_dbfs` is read, so with the mask off the two trees that differ
by exactly `ATH_FIT_CEIL` must write the same bytes. That is fifteen cells, and a claim that a
change reaches nothing is exactly the claim worth checking on every cell rather than the four I
happened to read.

`--erb-bands` is on in every cell. It is not the flag under test, but leaving it off would only
test the flat grid, which never sees the curve at all.
"""
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CUR = os.path.dirname(os.path.abspath(__file__))
PREV = os.path.join(os.environ.get("TEMP", ""), "opencode", "ath-prev", "rsc3_prototype")
CODEC = os.path.join(CUR, "rsc3_codec.py")
ORIG = open(CODEC, encoding="utf-8").read()
LINE = re.compile(r"^ATH_FIT_CEIL = .*$", re.M)
FIX = ("_cat15hf.wav", "_cat15.wav", "_soup15.wav")
BUDGETS = (16, 64, 256, 1024, 4096)

if not os.path.isdir(PREV):
    sys.exit(f"no before-tree at {PREV}: this gate compares two trees, it does not invent one")


def set_ceiling(value):
    with open(CODEC, "w", encoding="utf-8", newline="\n") as f:
        f.write(LINE.sub(f"ATH_FIT_CEIL = {value}", ORIG, count=1))


def blob_of(tree, wav, budget, tag):
    out = os.path.join(CUR, f"_fo{tag}.rsc3")
    for cmd in ([sys.executable, "rsc3_encode.py", os.path.abspath(wav), "-o", out,
                 "--budget", str(budget), "--no-ms", "--erb-bands"],
                [sys.executable, "rsc3_decode.py", out, "-o", os.path.join(CUR, f"_fo{tag}.wav")]):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=tree)
        if r.returncode:
            raise RuntimeError((r.stdout + r.stderr)[-300:])
    blob = open(out, "rb").read()
    os.remove(out)
    os.remove(os.path.join(CUR, f"_fo{tag}.wav"))
    return blob


bad = 0
for wav in FIX:
    for b in BUDGETS:
        set_ceiling("12.0")
        now = blob_of(CUR, wav, b, "_a")
        same = blob_of(PREV, wav, b, "_b") == now
        bad += not same
        print(f"  {wav:<13} budget {b:>5}   {'identical' if same else 'DIFFERS'}", flush=True)

with open(CODEC, "w", encoding="utf-8", newline="\n") as f:
    f.write(ORIG)
print(f"restored: {open(CODEC, encoding='utf-8').read() == ORIG}   cells differing: {bad} of "
      f"{len(FIX) * len(BUDGETS)}")
sys.exit(1 if bad else 0)
