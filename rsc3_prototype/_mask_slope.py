"""What the masking curve actually does across the band axis, on every frame.

The model is written down as a spread: masker power falls 10 dB per ERB upward and 25 dB per ERB
downward (`mask_db`, `spread_up`, `spread_down`). That is a claim about a slope, and a slope measured on
the wrong axis is 15% off, which is the mistake `_erb_rate` was written to stop. This measures it.

Three things the number needs to mean anything:

* It is taken on every frame, not one. A single frame prints a tidy -10.01 and looks like a proof.
* Only adjacent band pairs whose thresholds are off `QUIET_FLOOR_DBFS` count. Where no masker reached,
  the printed step is the constant talking, not the curve, and it happily averages itself into a
  slope.
* It is reported in both axes. If the model is right in ERB and wrong in octave, the dB/ERB column
  clusters on the constant and nothing in the dB/octave column does, which is the reading that rules
  the axis error out rather than assuming it away.

The reach is printed next to it, because a curve is only interesting where it is present: the share of
frames a pair is live on falls off well before the top of the band grid, and past that point any
question about high frequencies is answered by the floor, not by the mask.

Usage:  python _mask_slope.py SRC [SRC ...] [--width 32]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import librosa

import rsc3_codec as r3

N2 = 4096
SR = 48000


def steps(src, width):
    """Adjacent-band threshold steps, and which of them had a mask behind both ends."""
    x, _ = librosa.load(src, sr=SR, mono=True)
    ch = np.ascontiguousarray(np.asarray(x, np.float64))
    A = r3.amplitude(r3.analyse(ch, N2)[0], N2)
    nfr, nc = A.shape
    nb = nc // width
    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    thr = r3.threshold_dbfs(A_db, SR, nc, psycho=True).reshape(nfr, nb, width)
    # The band's own bins average out its mask, so a step between two band means is a step in the
    # curve. Nothing else about this geometry enters.
    mean = thr.mean(axis=2)
    hz = (np.arange(nb) + 0.5) * width * float(SR) / (2.0 * (N2 // 2))
    live = mean > r3.QUIET_FLOOR_DBFS + 1e-6
    z = 21.4 * np.log10(1.0 + 0.006 * hz)
    octv = np.log2(hz / 1000.0)
    both = live[:, 1:] & live[:, :-1]
    step = np.diff(mean, axis=1)
    return (hz, step[both] / np.tile(np.diff(z), (nfr, 1))[both],
            step[both] / np.tile(np.diff(octv), (nfr, 1))[both], both)


def report(name, width):
    hz, s_erb, s_oct, both = steps(os.path.join(HERE, name) if not os.path.isabs(name) else name,
                                   width)
    if s_erb.size < 100:
        print(f"{name}: too few masked band pairs to call a slope, {s_erb.size}")
        return
    print(f"{os.path.basename(name)}  {int(both.sum())} of {both.size} adjacent band pairs had a "
          f"masker off both ends, on the {width}-bin grid")
    for lab, v in (("dB/ERB", s_erb), ("dB/octave", s_oct)):
        print(f"   step per {lab:10s} median {float(np.median(v)):7.2f}   "
              f"mean {float(v.mean()):7.2f}   p10 {float(np.percentile(v, 10)):7.2f}   "
              f"p90 {float(np.percentile(v, 90)):7.2f}   sitting on -10 +/- 0.5: "
              f"{float((np.abs(v + 10.0) < 0.5).mean()) * 100:5.1f}%")
    reach = both.mean(axis=0)
    print("   frames the pair is live on:", "  ".join(
        f"{hz[k] / 1e3:.1f}k {float(reach[k]) * 100:3.0f}%" for k in range(0, reach.size, 8)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="+")
    ap.add_argument("--width", type=int, default=32, help="bins per band, as the encoder prices it")
    a = ap.parse_args()
    for name in a.src:
        report(name, a.width)
    print("   For reference the model's own constant is 10 dB per ERB upward, and a step is only a "
          "mask\nwhere both ends sit off the floor.")


if __name__ == "__main__":
    main()
