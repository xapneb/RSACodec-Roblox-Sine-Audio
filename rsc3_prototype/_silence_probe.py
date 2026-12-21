"""Does this codec make a noise where the source had silence? Answer with an exit code, not a table.

The hypothesis this was written to test was wrong, and the wrongness is the finding. The guess was
that a frame with nothing in it would leave the allocator with no legal bins, because `A > thr` has
to hold for a bin that is zero. It does not hold: `band_bits` prices a pyramid band at `20 log10`
of its L2 and guards that L2 with 1e-30, which reads as -300 dBFS, and a mask that is allowed to
fall below -300 answers the guard instead of the signal. So an empty band is legal in any frame,
the rank cut buys it when nothing better is on offer, the placer has no direction to put a pulse
in, and its forced fallback pulse carries the gain of a band whose exponent was never computed.
On material that opens in silence that decodes as a comb of band-centre tones at full scale - loud
enough to hurt - while the encoder's own ceiling logic stores a playback gain and calls the rest of
the file 30 dB too quiet.

So this walks material that starts in silence through the arms, in two trees, and fails when a
decode puts sound where the source had none. Every other instrument here scores level by pooling
against signal power, and that pooling is what let the artifact above read as a quality gain.

Arms are the shipping flag set, plus the same set with the mask off, so a bad result can be blamed
on the right thing: the mask, the geometry, or the pyramids.

Run:  python _silence_probe.py [wav]      (default _cat15.wav, which opens on silence)
      RSC_PREV=<ref> to pick the before-tree; the current checkout is one of the arms already.
"""
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from _trees import prev_tree
from rate_curve import audible_db, read_wav
import rsc3_codec as r3

N2 = 4096
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = ["--pvq", "--no-ms", "--no-fill", "--no-fill-shape", "--erb-bands", "--pvq-refine"]
ARMS = [
    ("erb-mask, shipped", BASE + ["--erb-mask"]),
    ("erb-mask + open 18", BASE + ["--erb-mask", "--erb-open", "18"]),
    ("bin mask, no --erb-mask", BASE),
]
RATE = os.environ.get("RSC_RATE", "32")
WAV = sys.argv[1] if len(sys.argv) > 1 else "_cat15.wav"
HEAD_MS = 100
# What an opening that the source left empty is allowed to decode to. A real transform edge or a
# fill floor is tens of dB under this; the bug this is watching for is twenty dB over the top.
LIMIT = -60.0
PEAK = re.compile(r"output peak ([+-][\d.]+) dBFS\s+playback gain ([+-][\d.]+) dB")


def one(tree, wav, flags):
    """Encode, then decode, and keep what both sides report about the level of the result."""
    tag = abs(hash(tuple(flags))) % 97
    out = os.path.join(HERE, f"_sp{tag:03d}.rsc3")
    dec = os.path.join(HERE, f"_sp{tag:03d}.wav")
    try:
        enc = ""
        for cmd in ([sys.executable, "rsc3_encode.py", os.path.abspath(wav), "-o", out,
                     "--bitrate", RATE] + flags,
                    [sys.executable, "rsc3_decode.py", out, "-o", dec]):
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=tree)
            if r.returncode:
                raise RuntimeError((r.stdout + r.stderr)[-400:])
            enc += r.stdout
        blob = open(out, "rb").read()
        x, sr = read_wav(os.path.abspath(wav), 15.0)
        y, _ = read_wav(dec, 15.0)
    finally:
        for f in (out, dec):
            if os.path.exists(f):
                os.remove(f)
    m = PEAK.search(enc)
    peak, gain = (float(m.group(1)), float(m.group(2))) if m else (0.0, 0.0)
    return blob, x, y, sr, peak, gain


def report(label, tree, wav, flags, bad):
    blob, x, y, sr, peak, gain = one(tree, wav, flags)
    n = min(x.shape[0], y.shape[0])
    m = np.abs(y[:n])
    h = int(sr * HEAD_MS / 1000)
    hd = float(m[:h].max())
    src = float(np.abs(x[:h]).max())
    loud = 20 * np.log10(max(hd, 1e-12))
    ae = agg = 0.0
    for c in range(x.shape[1]):
        adb = 20 * np.log10(np.maximum(np.abs(r3.amplitude(r3.analyse(x[:, c], N2)[0], N2)), 1e-30))
        a, s = audible_db(adb, y[:n, c] - x[:n, c], sr, adb.shape[1])
        ae += a
        agg += s
    rate = len(blob) * 8.0 / (x.shape[0] / sr) / 1000.0
    where = (f"{20*np.log10(max(src,1e-12)):+.0f} dBFS" if src > 1e-9 else "digital silence")
    verdict = ""
    if src < 1e-9 and loud > LIMIT:
        verdict = "   *** loud where the source was silent"
        bad.append(f"{label}: {HEAD_MS} ms of silence decoded to {loud:+.1f} dBFS peak")
    print(f"   {label:26} {rate:7.2f}k {10*np.log10(agg/max(ae,1e-300)):6.2f} dB   "
          f"encoder peak {peak:+6.1f} dBFS, stored gain {gain:+6.1f} dB   "
          f"head {loud:+6.1f} dBFS (source: {where})   file {20*np.log10(max(float(m.max()),1e-12)):+6.1f}"
          f" dBFS{verdict}", flush=True)


def main():
    if not os.path.exists(WAV):
        sys.exit(f"no fixture {WAV} (pass a path, or cut one that starts quietly)")
    if float(np.abs(read_wav(os.path.abspath(WAV), 0.1)[0][:100]).max()) > 1e-9:
        sys.exit(f"{WAV} does not open in silence, so this probe cannot fail for the right reason")
    print(f"fixture {WAV}   target {RATE} kbit/s   flags {' '.join(BASE)}   "
          f"head {HEAD_MS} ms must stay under {LIMIT:.0f} dBFS\n")
    bad = []
    for name, tree in (("this tree", HERE),
                       ("before-tree", prev_tree(os.environ.get("RSC_PREV")))):
        print(f"== {name}")
        for label, flags in ARMS:
            report(label, tree, WAV, flags, bad)
        print()
    print(("FAILED\n" + "\n".join(bad)) if bad else "every arm keeps silence where the source had it")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
