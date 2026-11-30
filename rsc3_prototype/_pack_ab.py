"""
_pack_ab.py - two bit maps, one table, measured off the files and the decoded samples.

Every arm is run through both CLIs: `rsc3_encode.py` writes the file, `rsc3_decode.py` reads it
with no knowledge of the model, and the score is computed on the samples the decoder wrote. The
encoder's own ES line is not the number here, even though the two agree by construction
(`test_roundtrip.py`); the point of this table is the file on disk, so the rate is the byte count
and the sound is the decode.

Gain-fitted ES is `rate_curve.fit_es`'s ruler: pooled over channels, the first three blocks and
the last block dropped, plain ES in a second column so a level offset cannot hide.

  python _pack_ab.py .perf_cache/bench20.wav phone.wav --bitrate 8 --bitrate 24 \\
      --arm pvq="--pvq --ms" --arm compact="--pvq --ms --pvq-compact"
"""
import argparse
import os
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
N2 = 4096
PY = sys.executable


def read_wav(path):
    w = wave.open(path, "rb")
    sr = w.getframerate()
    nch = w.getnchannels()
    raw = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768.0
    w.close()
    return raw.reshape(-1, nch), sr


def fit_es(x, y):
    """(plain ES, gain-fitted ES), pooled over channels - rate_curve's convention."""
    lo, hi = 3 * N2, min(len(x), len(y)) - N2
    num = den = den_fit = 0.0
    for c in range(x.shape[1]):
        a, b = x[lo:hi, c], y[lo:hi, c]
        g = float(np.dot(a, b)) / max(float(np.dot(b, b)), 1e-300)
        num += float(np.mean(a * a))
        den += float(np.mean((a - b) ** 2))
        den_fit += float(np.mean((a - g * b) ** 2))
    base = max(float(num), 1e-300)
    return (10 * np.log10(base / max(den, 1e-300)),
            10 * np.log10(base / max(den_fit, 1e-300)))


def run(script, argv):
    p = subprocess.run([PY, "-u", "-B", os.path.join(HERE, script), *argv],
                       cwd=HERE, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError((p.stdout + p.stderr)[-3000:])
    return p.stdout


def one(src, kbps, arm, args, tmp):
    out = f"{tmp}_{arm[0]}.rsc3"
    wav = f"{tmp}_{arm[0]}.wav"
    x, sr = read_wav(src)
    dur = x.shape[0] / sr
    run("rsc3_encode.py", [src, "-o", out, "--bitrate", str(kbps), *args])
    size = os.path.getsize(out)
    run("rsc3_decode.py", [out, "-o", wav])
    y, _ = read_wav(wav)
    es, esf = fit_es(x, y)
    return dict(arm=arm[0], bytes=size, kbps=size * 8.0 / dur / 1000.0 / x.shape[1],
                es=es, esf=esf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--bitrate", type=float, action="append", default=None)
    ap.add_argument("--arm", action="append", default=[],
                    help="name=flags passed to both the rate solve and the writer")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    arms = []
    for a in (args.arm or ["pvq=--pvq --ms"]):
        name, _, flags = a.partition("=")
        arms.append((name, flags.split()))
    rates = args.bitrate or [24.0]
    for src in args.files:
        print(f"\n{os.path.basename(src)}")
        print(f"   {'arm':12s} {'kbit/s/ch':>10s} {'file B':>10s}   {'ES':>7s} {'fitted ES':>10s}")
        for kbps in rates:
            for arm in arms:
                r = one(src, kbps, arm, arm[1], f"_ab_{os.path.basename(src)}")
                print(f"   {kbps:6g}k {r['arm']:12s} {r['kbps']:10.2f} {r['bytes']:10,}   "
                      f"{r['es']:7.2f} {r['esf']:10.2f}")
                if not args.keep:
                    for ext in (".rsc3", ".wav"):
                        p = f"_ab_{os.path.basename(src)}_{arm[0]}{ext}"
                        if os.path.exists(p):
                            os.remove(p)


if __name__ == "__main__":
    main()
