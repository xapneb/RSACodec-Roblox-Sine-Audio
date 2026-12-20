"""End-to-end rate-match of the ERB grid against the shipping uniform default.

Everything runs through both CLIs, on files that contain no side info about geometry: the
encoder prints the grid it chose, the decoder re-derives it from the header alone. That is the
claim shipping, so it is also the number the README quotes.

Rulers come from rate_curve: plain ES, and audible dB, which is the error the ORIGINAL's mask
lets through and cannot be paid off by hiding noise under it. The point of running the CLIs
instead of the in-process probe is that a round trip through bytes is the only measurement
where a geometry that desyncs has nowhere to hide.
"""
import argparse
import math
import os
import re
import subprocess
import sys

import numpy as np

import rsc3_codec as r3
from rate_curve import audible_db, read_wav

N2 = 4096
HERE = os.path.dirname(os.path.abspath(__file__))

ARMS = {"uniform": [], "erb": ["--erb-bands"],
        "uniform+pvq": ["--pvq"], "erb+pvq": ["--erb-bands", "--pvq"],
        "erb+pvq+refine": ["--erb-bands", "--pvq", "--pvq-refine"],
        "uniform+pvq+refine": ["--pvq", "--pvq-refine"]}
FIXTURES = ("_cat15.wav", "_soup15.wav")
RATES = (24, 32, 64)
# Extra flags put on every arm, not one: the shipping file and the raw-bin file the probe
# measured are different streams, and an arm that quietly differs is how a table lies.
BASE_FLAGS: list[str] = []


def encode(wav, out, extra):
    cmd = [sys.executable, os.path.join(HERE, "rsc3_encode.py"), wav, "-o", out] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if r.returncode:
        raise RuntimeError(f"encode failed: {r.stdout}{r.stderr}")
    return r.stdout


def decode(rsc, wav):
    cmd = [sys.executable, os.path.join(HERE, "rsc3_decode.py"), rsc, "-o", wav]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if r.returncode:
        raise RuntimeError(f"decode failed: {r.stdout}{r.stderr}")


def measure(src, kbps, extra):
    extra = list(extra) + BASE_FLAGS
    x, sr = read_wav(src, 15.0)
    nfr = r3.amplitude(r3.analyse(x[:, 0], N2)[0], N2).shape[0]
    tmp = f"_ms_{os.path.basename(src)[:-4]}_{kbps}_{'erb' if extra else 'uni'}"
    pay = tmp + ".rsc3"
    wav = tmp + ".wav"
    try:
        enc_out = encode(src, pay, extra + ["--bitrate", str(kbps)])
        decode(pay, wav)
        y, sr2 = read_wav(wav, 15.0)
        n = min(x.shape[0], y.shape[0])
        # file bytes over duration: what the container actually costs, not what the search meant
        kbps_got = os.path.getsize(pay) * 8.0 / (n / sr) / 1000.0
        m = re.search(r"budget (\d+) b/f", enc_out)
        bpf = int(m.group(1)) if m else -1
        aud_e = aud_s = 0.0
        sig = err = 0.0
        lo = 3 * N2
        for c in range(x.shape[1]):
            A = r3.amplitude(r3.analyse(x[:, c], N2)[0], N2)
            adb = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
            ae, asig = audible_db(adb, y[:n, c] - x[:n, c], sr, nfr)
            aud_e += ae
            aud_s += asig
            sig += float(np.mean(x[lo:n, c] ** 2))
            err += float(np.mean((x[lo:n, c] - y[lo:n, c]) ** 2))
        return (kbps_got, bpf,
                10.0 * math.log10(sig / max(err, 1e-300)),
                -10.0 * math.log10(max(aud_e, 1e-300) / max(aud_s, 1e-300)))
    finally:
        for f in (pay, wav):
            try:
                os.remove(f)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--flags", default="", help="appended to every arm's encode, e.g. --no-fill")
    ap.add_argument("--fixtures", default=",".join(FIXTURES))
    ap.add_argument("--rates", default=",".join(str(r) for r in RATES))
    args = ap.parse_args()
    global BASE_FLAGS
    BASE_FLAGS = args.flags.split() if args.flags else []
    if BASE_FLAGS:
        print(f"flags on every arm: {' '.join(BASE_FLAGS)}\n")
    print(f"{'file':>10} {'kbit/s':>13}   {'budget':>7}   {'ES':>7}   {'audible':>8}   arm")
    for src in args.fixtures.split(","):
        for rate in [int(t) for t in args.rates.split(",")]:
            for arm, extra in ARMS.items():
                got, bpf, es, aud = measure(src.strip(), rate, extra)
                print(f"{src.strip():>10} {got:6.2f}/{rate:<3d}   {bpf:>7d}   {es:7.2f}   {aud:8.2f}   {arm}")
        print()


if __name__ == "__main__":
    main()
