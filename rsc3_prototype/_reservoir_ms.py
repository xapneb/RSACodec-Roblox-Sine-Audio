"""Why the spread is worth nothing on `cat15` at 24 kbit/s, when the downmix probe said +1.11 dB.

The mono probe and the shipping CLI disagree by more than a dB in that one cell. Two things sit
between them: the downmix folds both channels into one, and mid/side is chosen per band by a rate
/distortion search, so bits already move between channels on their own. A reservoir that moved bits
between *frames* might duplicate a discount M/S is already giving, or it might collide with it.

Same file, same rate, four arms, so the answer is either "mid/side was it" or "it was the downmix",
and not a guess about which of the two was it.

Run:  python _reservoir_ms.py
Env:  FIX="_cat15.wav,_cat15hf.wav"  BR="24,64"
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("PYTHON", sys.executable)


def encode(src, kbps, extra):
    out = os.path.join(os.environ.get("TMP", HERE), "ab2_%s.rsc3" % abs(hash(tuple(extra))))
    r = subprocess.run([PY, "rsc3_encode.py", src, "-o", out, "--bitrate", kbps] + extra,
                       capture_output=True, text=True, cwd=HERE)
    if r.returncode:
        print(r.stdout[-600:], r.stderr[-600:], flush=True)
        raise SystemExit("encoder failed on " + " ".join(extra))
    es = rate = spread = None
    for line in r.stdout.splitlines():
        if "ES " in line and "kbit/s" in line:
            rate = float(line.split()[0])
            es = float(line.rsplit("ES ", 1)[1].split()[0])
        # Keep the first hit: the flag summary at the end names the reservoir too, without the
        # spread, and a parse that takes the last match reports the spread as absent.
        if spread is None and "planes per frame on average" in line:
            spread = line.split("average (")[1].split(")")[0]
    return es, rate, spread, os.path.getsize(out)


for clip in os.environ.get("FIX", "_cat15.wav,_cat15hf.wav").split(","):
    src = clip if os.path.isabs(clip) else os.path.join(HERE, clip)
    if not os.path.exists(src):
        print("SKIP", clip, flush=True)
        continue
    for kbps in os.environ.get("BR", "24,64").split(","):
        rows = {}
        for tag, extra in (("ms flat", []), ("ms spread", ["--reservoir"]),
                           ("no-ms flat", ["--no-ms"]), ("no-ms spread", ["--reservoir", "--no-ms"])):
            rows[tag] = encode(src, kbps, extra) + (extra,)
        print("\n== %s  %s kbit/s" % (os.path.basename(clip), kbps), flush=True)
        for tag in ("ms flat", "ms spread", "no-ms flat", "no-ms spread"):
            es, rate, spread, size, extra = rows[tag]
            base = rows["ms flat" if tag.startswith("ms") else "no-ms flat"][0]
            print("   %-11s %7.3f dB  %7.2f kbit/s  %8s B  mean spread %s   ES %+6.2f dB"
                  % (tag, es, rate, format(size, ","), spread or "-", es - base), flush=True)
