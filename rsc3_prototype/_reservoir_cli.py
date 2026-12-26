"""Flag off, flag on, same file, landed rate. What does the reservoir actually buy through the CLI?

The probes measured a mono downmix. The shipping default is stereo with mid/side chosen by a rate
/distortion search, and that decision already moves bits between channels, so a reservoir that
earns 4 dB on a downmix may earn nothing on the real thing - or may earn it in a different place.

Four encodes per file, two rates, and the encoder's own ES for each, with the drift line kept
because an unaccounted field is the only way these numbers could be lies.
"""
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("PYTHON", sys.executable)

for clip in os.environ.get("FIX", "_cat15.wav,_soup15.wav").split(","):
    src = clip if os.path.isabs(clip) else os.path.join(HERE, clip)
    if not os.path.exists(src):
        print(f"SKIP {clip}", flush=True)
        continue
    for kbps in os.environ.get("BR", "12,24,64").split(","):
        rows = []
        for label, extra in (("flat", []), ("reservoir", ["--reservoir"])):
            out = os.path.join(os.environ.get("TMP", HERE), f"ab_{label}_{kbps}.rsc3")
            r = subprocess.run([PY, "rsc3_encode.py", src, "-o", out, "--bitrate", kbps] + extra,
                               capture_output=True, text=True, cwd=HERE)
            if r.returncode:
                print(r.stdout[-800:], r.stderr[-800:], flush=True)
                raise SystemExit(f"{clip} {kbps} {label}: encoder failed")
            es = rate = budget = spread = None
            for line in r.stdout.splitlines():
                if "ES " in line and "kbit/s" in line:
                    rate = float(line.split()[0])
                    es = float(line.rsplit("ES ", 1)[1].split()[0])
                if "bit reservoir" in line:
                    spread = line.split("average (")[1].split(")")[0] if "average (" in line else "-"
                if "budget " in line and " b/f" in line:
                    budget = line.split()[1]
            rows.append((label, es, rate, budget, spread if label == "reservoir" else "-",
                         os.path.getsize(out)))
        f = next(x for x in rows if x[0] == "flat")
        v = next(x for x in rows if x[0] == "reservoir")
        print(f"{os.path.basename(clip):14s} {float(kbps):5.0f} kbit/s   "
              f"flat {f[1]:7.3f} dB {f[5]:9,d} B  budget {f[3]:>5s}   "
              f"reservoir {v[1]:7.3f} dB {v[5]:9,d} B  mean {v[3]:>5s} spread {v[4] or '-':>9s}   "
              f"ES {v[1] - f[1]:+6.2f} dB   rate {100.0 * (v[2] - f[2]) / f[2]:+5.2f}%", flush=True)
