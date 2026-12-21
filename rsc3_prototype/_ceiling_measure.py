"""Measure the ATH ceiling the way the README quotes it: equal --budget, both trees.

Six arms and one file at shipping budgets is not a null, it is the plateau: the threshold gates
what may be bought and the waterfill decides what is bought, so below about 1024 b/f every
every ceiling writes the same bytes and the interesting number is *where they part*. This walks the
budgets until they do, for both fixtures that matter, and prints rate and the ruler's dB together -
rate is what ships, dB is what the change is buying, and neither number alone says anything.

The before-tree is `ath-prev`, one commit back, differing by `ATH_FIT_CEIL` alone. Everything here
runs as a subprocess in that tree because the encoder is deterministic and a monkeypatch in the
parent would not cross a process boundary.

`--no-ms` on every arm: mid-side takes bits for a difference signal, and it is the one dial that
lets two arms with different HF thresholds look alike by spending elsewhere.

Worth having straight because it is what the plateau is made of: `--budget` is a plane count, not
file bits. The rate search converts, `plane_budget_for` finds the plane count whose written fields
land on the target bits per frame, and this flag skips the conversion - which is why 1024, 2048 and
4096 all write 172.69 kbit/s, and why a flat budget curve is a legal result here and not a bug.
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
LINE = re.compile(r"^ATH_FIT_CEIL = .*$", re.M)
FIX = ("_cat15hf.wav", "_soup15.wav", "_cat15.wav")
BUDGETS = (16, 64, 256, 1024, 4096)


def set_ceiling(value):
    with open(CODEC, "w", encoding="utf-8", newline="\n") as f:
        f.write(LINE.sub(f"ATH_FIT_CEIL = {value}", ORIG, count=1))


def arm(tree, wav, budget, tag, mask):
    out = os.path.join(CUR, f"_ce{tag}.rsc3")
    dec = os.path.join(CUR, f"_ce{tag}.wav")
    flags = ["--erb-bands"] + (["--erb-mask"] if mask else [])
    for cmd in ([sys.executable, "rsc3_encode.py", os.path.abspath(wav), "-o", out,
                 "--budget", str(budget), "--no-ms"] + flags,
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
    return (len(blob) * 8 / (x.shape[0] / sr) / 1000.0,
            10 * np.log10(agg / max(ae, 1e-300)), blob)


if not os.path.isdir(PREV):
    sys.exit(f"no before-tree at {PREV}")

set_ceiling("12.0")
try:
    for mask in (True, False):
        print(f"== erb scalar, mask {'ON' if mask else 'OFF'}: held16 (one commit back) vs "
              f"cap 12.0 dB SPL (HEAD) ==", flush=True)
        for wav in FIX:
            for b in BUDGETS:
                r16, d16, b16 = arm(PREV, wav, b, "_b", mask)
                r12, d12, b12 = arm(CUR, wav, b, "_a", mask)
                if b12 == b16:
                    verdict = "identical"
                elif len(b12) == len(b16):
                    verdict = f"{sum(x != y for x, y in zip(b12, b16))} bytes differ at same size"
                else:
                    verdict = f"{len(b16)} -> {len(b12)} bytes"
                print(f"  {wav:<13} budget {b:>5}: held16 {r16:8.2f}k {d16:6.2f} dB   "
                      f"cap12 {r12:8.2f}k {d12:6.2f} dB   {verdict}", flush=True)
        print(flush=True)
finally:
    with open(CODEC, "w", encoding="utf-8", newline="\n") as f:
        f.write(ORIG)
    print(f"codec restored: {open(CODEC, encoding='utf-8').read() == ORIG}")
