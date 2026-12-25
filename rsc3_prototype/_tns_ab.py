"""Export the listening pairs for frequency-axis prediction, so the call is made by ear.

EAR says a few fixtures move and the rest do not, which is exactly the situation where a metric
opinion is not a decision. This writes the two sides of that opinion into `listening/`, with the arm
that has the filter named `tns` so the key is not written in a place where a player can read it.

Both arms come out of the two CLIs rather than out of a private harness. That is deliberate: the
first version encoded through `encode_channel` directly, mono, mid/side off, and the gate filtered
91% of `_soup15` where the shipped encoder says 78% - the gate reads the mask, and mid/side changes
the mask. An A/B pair is only evidence about shipping if it *is* shipping.

Two properties this version has and the previous one did not.

**Same number of bytes, not the same target rate.** `--bitrate` matches a *target*, and the two arms
have different cost curves, so `--bitrate 32` handed the filtered arm 3.5% fewer bits on `_soup15`
and 1.5% *more* on `_cat15` and called it a comparison. Here the off arm is set to the target, and
the filtered arm is solved to the off arm's byte count. `--budget` spends exactly (payload bits is a
sum of fields, so file size is linear in budget), which means one encode tells you the correction and
two gets you within a byte or two.

**One gain for the pair.** A pair whose two sides peak differently is comparable by artifact, not by
ear, so the headroom gain is picked from the *worst* peak of the two and applied to both - never
per arm, which would be a level cue dressed up as normalization.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "listening")
PY = sys.executable
FIXTURES = [("_cat15", "_cat15.wav"), ("_cat15hf", "_cat15hf.wav"),
            ("_soup15", "_soup15.wav"), ("bike", "bike.wav"), ("hold", "hold.wav")]
N2 = 4096
KBPS = os.environ.get("TNS_KBPS", "32")
DUR = float(os.environ.get("TNS_DUR", "15"))


def run(args, cwd):
    p = subprocess.run([PY] + args, cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{args[-2:]} -> {p.returncode}: {(p.stderr or p.stdout)[-400:]}")
    return p.stdout


def clip(src, tmp, name):
    """A clip, not a truncate of the whole file. Stereo, because that is what ships."""
    y, sr = sf.read(src, always_2d=True)
    n = int(DUR * sr)
    if len(y) <= n:
        return src
    out = os.path.join(tmp, f"{name}_clip.wav")
    sf.write(out, np.ascontiguousarray(y[:n]), sr)
    return out


def encode(src, stream, budget, extra):
    """Spend a budget and report the byte count. `--budget` skips the rate search entirely, so the
    file size is whatever this budget buys and nothing else."""
    run([os.path.join(HERE, "rsc3_encode.py"), src, "-o", stream, "--budget", str(int(budget))]
        + extra, cwd=HERE)
    return os.path.getsize(stream)


def solve(src, stream, target_bytes, extra, budget, st=None):
    """Drive the budget until this arm's file matches `target_bytes`.

    A budget is a plane count and not a bit count. Under PVQ the same plane is worth wildly different
    amounts depending on how many bands are live, so budget -> bytes is monotone and decidedly not
    linear; the Newton step that used to be here stalled on `_cat15` at +1.9% and called it a match.
    This keeps a bracket instead, probes where the two endpoints say the answer is, and takes the
    closest file it found rather than the last one it wrote.
    """
    cache = (st if st is not None else {}).setdefault("cache", {})
    best, best_err = None, 1 << 60

    def probe(b):
        b = max(1, int(b))
        if b not in cache:
            cache[b] = encode(src, stream, b, extra)
            print(f"      probe {b:5d} b/f -> {cache[b]:8,d} B", flush=True)
        return cache[b]

    lo, hi = None, None
    b = budget
    for _ in range(14):
        n = probe(b)
        err = n - target_bytes
        if abs(err) < best_err:
            best, best_err = b, abs(err)
        if abs(err) <= 16:                    # about a plane; below this the arms are the same file
            break
        if err > 0:
            hi = b
        else:
            lo = b
        if hi is None:                        # nothing overshoots yet, keep doubling upward
            b = max(b * 2, 1)
            continue
        if lo is None:                        # overshoot found before any fit: grow down from it
            b = max(1, b // 2)
            continue
        if hi - lo <= 1:
            break
        n_lo, n_hi = probe(lo), probe(hi)
        b = lo + int(round((target_bytes - n_lo) * (hi - lo) / float(max(n_hi - n_lo, 1))))
        b = min(hi - 1, max(lo + 1, b))
    encode(src, stream, best, extra)
    return best, os.path.getsize(stream)


def frame_count(n_samples, n2):
    return max(1, n_samples // (n2 // 2))


def main():
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, "_tns_ab_tmp")
    os.makedirs(tmp, exist_ok=True)
    print(f"prediction A/B, both CLIs, {DUR:g}s stereo clips, target {KBPS} kbit/s per channel",
          flush=True)
    for name, path in FIXTURES:
        src = path if os.path.isabs(path) else os.path.join(HERE, path)
        if not os.path.exists(src):
            print(f"  {name}: SKIP ({path} not here)")
            continue
        src = clip(src, tmp, name)
        y0, sr = sf.read(src, always_2d=True)
        nfr = frame_count(len(y0), N2)
        nch = y0.shape[1]
        # Bytes the target rate buys for the whole file: the rate is per channel and the file holds
        # both of them. An earlier version of this line left nch out and matched half the rate it
        # printed, which is the same mistake as a pair where one side is quieter.
        target = int(round(float(KBPS) * 1000.0 * len(y0) / sr / 8.0 * nch))
        st = {}
        off_stream = os.path.join(tmp, f"{name}_off.rsc3")
        kb_off, n_off = solve(src, off_stream, target, [], 512, st)
        st = {}                      # the second arm's cost curve is different; re-probe it
        kb_on, n_on = solve(src, os.path.join(tmp, f"{name}_tns.rsc3"), n_off, ["--tns"], kb_off, st)

        wavs, peaks, claims = [], [], {}
        for tag, stream, kb in (("off", off_stream, kb_off), ("tns",
                              os.path.join(tmp, f"{name}_tns.rsc3"), kb_on)):
            wav = os.path.join(OUT, f"tns_{name}_{tag}.wav")
            out = run([os.path.join(HERE, "rsc3_encode.py"), src, "-o", stream,
                       "--budget", str(int(kb))] + (["--tns"] if tag == "tns" else []), cwd=HERE)
            run([os.path.join(HERE, "rsc3_decode.py"), stream, "-o", wav], cwd=HERE)
            os.remove(stream)
            y, sr = sf.read(wav, always_2d=True)
            wavs.append((wav, y, sr))
            peaks.append(float(np.abs(y).max()))
            claims[tag] = [l.strip() for l in out.splitlines() if "prediction" in l]
        g = min(1.0, 1.0 / max(peaks)) if peaks and max(peaks) > 0 else 1.0
        if g < 1.0:
            for wav, y, sr in wavs:
                sf.write(wav, np.ascontiguousarray(y * g), sr, subtype="PCM_16")
        nbytes = [os.path.getsize(w[0]) for w in wavs]
        clamped = [int(np.sum(np.abs(y) >= 1.0)) for _, y, _ in wavs]
        same_len = wavs[0][1].shape == wavs[1][1].shape
        resid = n_on - n_off
        if abs(resid) > 512:        # more than a plane on a clip this long: the pair is not matched
            print(f"  {name}  *** arms differ by {resid:+,d} B, budget search did not converge; "
                  f"listening to this pair means listening to a rate difference")
        print(f"  {name}  off {n_off:8,d} B @{kb_off:4d} b/f   tns {n_on:8,d} B @{kb_on:4d} b/f"
              f"   delta {resid:+6,d} B ({100.0 * resid / n_off:+.2f}%)"
              f"   pair gain {20 * np.log10(g):+.2f} dB   clipped {clamped[0]}/{clamped[1]}"
              f"{'   *** arms differ in length' if not same_len else ''}")
        print(f"    {claims['tns'][0] if claims['tns'] else 'no prediction line'}", flush=True)
    print(f"\nfiles are in {OUT}")


if __name__ == "__main__":
    main()
