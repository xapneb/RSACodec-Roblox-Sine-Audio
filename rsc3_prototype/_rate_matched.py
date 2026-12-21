"""Does the ATH ceiling win at equal rate, or only when allowed to spend more?

The ceiling spends more: on `cat15hf` at 1024 planes/frame the cap writes 200 kbit/s where holding
16 kHz writes 172. Quoting that as +1.9 dB is quoting both numbers at once, and a bigger file
always measures better. The question a shipping decision turns on is the other one: hand the cap
arm the held arm's bitrate and ask what it does with it.

So this finds, by bisection over `--budget` (which is a plane count, not file bits), the largest
cap-arm budget that stays at or under the held arm's rate, and reports both dBs at that point. The
plane count is a staircase, so the matched rate lands a little under, which is stated and not
hidden - a cap measured at 99.4% of the other arm's bits is measured slightly generously.

If the matched arm is equal or better, the ceiling is free where the floor had authority and the
README gets to say so. If it is worse, then the gain was the 16% and not the physics, and that has
to go in the README too.

Fixtures are the ones git keeps out; `cat15hf` is the one with HF in it, which is the only reason
any of this was measurable. The before-tree is `ath-prev`, one commit back.
"""
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import rsc3_codec as r3
from rate_curve import audible_db, read_wav

N2 = 4096
CUR = os.path.dirname(os.path.abspath(__file__))
PREV = os.path.join(os.environ.get("TEMP", ""), "opencode", "ath-prev", "rsc3_prototype")
CODEC = os.path.join(CUR, "rsc3_codec.py")
ORIG = open(CODEC, encoding="utf-8").read()
FIX = ("_cat15hf.wav", "_soup15.wav", "_cat15.wav")


def run(tree, wav, budget, tag):
    out = os.path.join(CUR, f"_rm{tag}.rsc3")
    dec = os.path.join(CUR, f"_rm{tag}.wav")
    for cmd in ([sys.executable, "rsc3_encode.py", os.path.abspath(wav), "-o", out,
                 "--budget", str(budget), "--no-ms", "--erb-bands", "--erb-mask"],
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
    return len(blob) * 8 / (x.shape[0] / sr) / 1000.0, 10 * np.log10(agg / max(ae, 1e-300))


if not os.path.isdir(PREV):
    sys.exit(f"no before-tree at {PREV}")

for wav in FIX:
    base_rate, base_db = run(PREV, wav, 1024, "_h")
    print(f"== {wav}: held16 @1024 b/f = {base_rate:7.2f} kbit/s, {base_db:6.2f} dB")
    lo, hi = 8, 1024
    lo_rate, _ = run(CUR, wav, lo, "_l")
    if lo_rate > base_rate:
        print("   cap arm is already over the held arm's rate at 8 b/f; no match exists")
        continue
    while hi - lo > 1:
        mid = (lo + hi) // 2
        r_mid, _ = run(CUR, wav, mid, "_m")
        if r_mid <= base_rate:
            lo, lo_rate = mid, r_mid
        else:
            hi = mid
    rate_at, db_at = run(CUR, wav, lo, "_a")
    print(f"   cap12 @{lo:>5} b/f = {rate_at:7.2f} kbit/s ({100 * rate_at / base_rate:5.1f}% of "
          f"held) {db_at:6.2f} dB   vs held {base_db:6.2f} dB   "
          f"{'cap wins' if db_at >= base_db else 'cap loses'} "
          f"({'+' if db_at - base_db >= 0 else ''}{db_at - base_db:.2f} dB)")
    print(flush=True)

with open(CODEC, "w", encoding="utf-8", newline="\n") as f:
    f.write(ORIG)
print(f"codec restored: {open(CODEC, encoding='utf-8').read() == ORIG}")
